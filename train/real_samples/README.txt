把实际数字卡片的照片放在这个目录，命名为：
  1.jpg  2.jpg  3.jpg  4.jpg  5.jpg  6.jpg  7.jpg  8.jpg

拍照要求：
- 数字正对镜头，尽量占画面大一些
- 光照均匀，避免反光和阴影
- 一个文件只拍一个数字

然后回到项目根目录运行：
  python train/train_digit.py

脚本会自动混合合成数据和这些真实照片重新训练，
生成新的 models/digit18.onnx，传到板子覆盖即可。
