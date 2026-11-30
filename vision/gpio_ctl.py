"""GPIO 控制：检测到指定类别时触发引脚输出。"""

import os
import re
import threading
import time


def pin_to_number(pin):
    """把 GPIO3_C5 这样的名称换算为 sysfs 编号。"""
    matched = re.fullmatch(r"GPIO(\d+)_([A-D])(\d+)", str(pin).strip().upper())
    if not matched:
        raise ValueError("无法识别的引脚名称: %s" % pin)
    bank = int(matched.group(1))
    group = ord(matched.group(2)) - ord("A")
    index = int(matched.group(3))
    return bank * 32 + group * 8 + index


class GPIOBackend:
    def write(self, pin, level):
        raise NotImplementedError

    def cleanup(self, pins):
        pass


class NoopGPIO(GPIOBackend):
    """在无 GPIO 的环境下运行，仅打印日志。"""

    def write(self, pin, level):
        print("[GPIO-noop] %s -> %s" % (pin, level))


class SysfsGPIO(GPIOBackend):
    """通过 /sys/class/gpio 控制引脚。"""

    def __init__(self):
        self._value_paths = {}

    @staticmethod
    def _write(path, value):
        with open(path, "w", encoding="ascii") as f:
            f.write(str(value))

    def _value_path(self, pin):
        if pin in self._value_paths:
            return self._value_paths[pin]

        number = pin_to_number(pin)
        base = "/sys/class/gpio/gpio%d" % number
        if not os.path.exists(base):
            self._write("/sys/class/gpio/export", number)
            deadline = time.monotonic() + 0.5
            while not os.path.exists(base) and time.monotonic() < deadline:
                time.sleep(0.01)
        self._write(os.path.join(base, "direction"), "out")

        value_path = os.path.join(base, "value")
        self._value_paths[pin] = value_path
        return value_path

    def write(self, pin, level):
        self._write(self._value_path(pin), 1 if level else 0)

    def cleanup(self, pins):
        for pin in pins:
            try:
                number = pin_to_number(pin)
                if os.path.exists("/sys/class/gpio/gpio%d" % number):
                    self._write("/sys/class/gpio/unexport", number)
            except (OSError, ValueError):
                pass
        self._value_paths.clear()


def _make_backend(name):
    if name == "noop":
        return NoopGPIO()
    if name == "sysfs":
        return SysfsGPIO()
    if name in (None, "auto"):
        if os.path.isdir("/sys/class/gpio") and os.access(
            "/sys/class/gpio/export", os.W_OK
        ):
            return SysfsGPIO()
        return NoopGPIO()
    raise ValueError("不支持的 GPIO backend: %s" % name)


class GPIOManager:
    def __init__(self, config=None):
        config = config or {}
        self.backend = _make_backend(config.get("backend", "auto"))
        self.rules = list(config.get("rules") or [])
        self.min_interval = float(config.get("min_interval", 0.0))
        self._last_trigger = {}
        self._timers = {}

        for rule in self.rules:
            if "pin" not in rule or "class" not in rule:
                raise ValueError("GPIO 规则必须包含 class 和 pin 字段")
            pin_to_number(rule["pin"])
            if config.get("init_idle", True):
                self._write_rule(rule, False)

    @staticmethod
    def _level(rule, active):
        active_high = bool(rule.get("active_high", True))
        return 1 if bool(active) == active_high else 0

    def _write_rule(self, rule, active):
        try:
            self.backend.write(rule["pin"], self._level(rule, active))
        except OSError as exc:
            print("[GPIO] 写 %s 失败: %s" % (rule["pin"], exc))

    def trigger(self, rule):
        pin = rule["pin"]
        now = time.monotonic()
        last = self._last_trigger.get(pin, float("-inf"))
        if now - last < self.min_interval:
            return

        self._last_trigger[pin] = now
        old_timer = self._timers.pop(pin, None)
        if old_timer is not None and old_timer.is_alive():
            old_timer.cancel()

        self._write_rule(rule, True)
        hold = float(rule.get("hold_seconds", 1.0))
        timer = threading.Timer(hold, lambda: self._write_rule(rule, False))
        timer.daemon = True
        self._timers[pin] = timer
        timer.start()

    def update(self, detections):
        labels = {det.get("label") for det in detections}
        class_ids = {det.get("class_id") for det in detections}
        for rule in self.rules:
            by_label = rule.get("class") in labels
            by_id = "class_id" in rule and rule["class_id"] in class_ids
            if by_label or by_id:
                self.trigger(rule)

    def close(self):
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()
        for rule in self.rules:
            self._write_rule(rule, False)
        self.backend.cleanup({rule["pin"] for rule in self.rules})
