#include "yolo_model.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

#define YOLO_STR(x) #x
#define YOLO_XSTR(x) YOLO_STR(x)

namespace yolo {

namespace {

void appendVarint(std::string &out, uint64_t val) {
  while (val >= 0x80) {
    out.push_back(static_cast<char>((val & 0x7F) | 0x80));
    val >>= 7;
  }
  out.push_back(static_cast<char>(val));
}

void appendTag(std::string &out, uint32_t field_num, uint32_t wire_type) {
  appendVarint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void appendBytes(std::string &out, uint32_t field_num,
                 const std::string &data) {
  appendTag(out, field_num, 2);
  appendVarint(out, data.size());
  out.append(data);
}

void appendInt64(std::string &out, uint32_t field_num, int64_t val) {
  appendTag(out, field_num, 0);
  appendVarint(out, static_cast<uint64_t>(val));
}

auto encodeValueInfo(const std::string &name, int32_t elem_type,
                     const std::vector<int64_t> &dims,
                     bool dynamic_batch = false) -> std::string {
  std::string shape_msg;
  for (size_t i = 0; i < dims.size(); ++i) {
    std::string dim_msg;
    if (i == 0 && dynamic_batch) {
      appendBytes(dim_msg, 2, "batch_size");
    } else {
      appendInt64(dim_msg, 1, dims[i]);
    }
    appendBytes(shape_msg, 1, dim_msg);
  }
  std::string tensor_type_msg;
  appendInt64(tensor_type_msg, 1, elem_type);
  appendBytes(tensor_type_msg, 2, shape_msg);

  std::string type_msg;
  appendBytes(type_msg, 1, tensor_type_msg);

  std::string vi_msg;
  appendBytes(vi_msg, 1, name);
  appendBytes(vi_msg, 2, type_msg);
  return vi_msg;
}

auto encodeTensor(const std::string &name, int32_t elem_type,
                  const std::vector<int64_t> &dims,
                  const std::vector<float> &f32_values) -> std::string {
  std::string t_msg;
  for (int64_t d : dims) {
    appendInt64(t_msg, 1, d);
  }
  appendInt64(t_msg, 2, elem_type);
  appendBytes(t_msg, 8, name);

  std::string raw;
  if (elem_type == 10 /* FLOAT16 */) {
    cv::Mat src(1, static_cast<int>(f32_values.size()), CV_32F,
                const_cast<float *>(f32_values.data()));
    cv::Mat dst;
    cv::convertFp16(src, dst);
    raw.resize(f32_values.size() * sizeof(uint16_t));
    std::memcpy(raw.data(), dst.data, raw.size());
  } else {
    raw.resize(f32_values.size() * sizeof(float));
    std::memcpy(raw.data(), f32_values.data(), raw.size());
  }
  appendBytes(t_msg, 9, raw);
  return t_msg;
}

auto encodeIdentityNode(const std::string &in_name,
                        const std::string &out_name) -> std::string {
  std::string node;
  appendBytes(node, 1, in_name);
  appendBytes(node, 2, out_name);
  appendBytes(node, 4, "Identity");
  return node;
}

auto writeYoloSynthetic(const std::string &filename,
                        const std::vector<int64_t> &out_dims,
                        const std::vector<float> &out_vals, int img_size = 640,
                        bool fp16 = false, bool dynamic_batch = false)
    -> std::filesystem::path {
  const int32_t elem_type = fp16 ? 10 : 1;

  std::string graph;
  appendBytes(graph, 1, encodeIdentityNode("out_init", "output0"));
  appendBytes(graph, 2, "synthetic_yolo");
  appendBytes(graph, 5, encodeTensor("out_init", elem_type, out_dims, out_vals));
  appendBytes(graph, 11,
              encodeValueInfo("images", elem_type, {1, 3, img_size, img_size},
                              dynamic_batch));
  appendBytes(graph, 12, encodeValueInfo("output0", elem_type, out_dims));

  std::string opset;
  appendBytes(opset, 1, "");
  appendInt64(opset, 2, 17);

  std::string model;
  appendInt64(model, 1, 8);
  appendBytes(model, 7, graph);
  appendBytes(model, 8, opset);

  auto path = std::filesystem::temp_directory_path() / filename;
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
  return path;
}

auto buildStandardNmsModel(const std::string &filename, bool fp16 = false,
                           bool dynamic_batch = false)
    -> std::filesystem::path {
  // Shape [1, 4+5, 10] -> 5 classes, 10 predictions
  const int num_classes = 5;
  const int num_attrs = 4 + num_classes;
  const int num_preds = 10;
  std::vector<float> vals(num_attrs * num_preds, 0.0F);

  auto set_pred = [&](int i, float cx, float cy, float w, float h, int cls,
                      float score) {
    vals[0 * num_preds + i] = cx;
    vals[1 * num_preds + i] = cy;
    vals[2 * num_preds + i] = w;
    vals[3 * num_preds + i] = h;
    vals[(4 + cls) * num_preds + i] = score;
  };

  // Class 2 high-score box + overlapping duplicate (must be suppressed by NMS)
  set_pred(0, 320.0F, 320.0F, 120.0F, 80.0F, 2, 0.92F);
  set_pred(1, 324.0F, 322.0F, 120.0F, 80.0F, 2, 0.70F);
  // Same box location but different class 4 (must NOT be suppressed!)
  set_pred(2, 320.0F, 320.0F, 120.0F, 80.0F, 4, 0.85F);

  return writeYoloSynthetic(filename, {1, num_attrs, num_preds}, vals, 640,
                            fp16, dynamic_batch);
}

} // namespace

TEST(ModelTest, NonExistentModelThrows) {
  EXPECT_THROW(YOLOModel("non_existent_yolo.onnx", "cpu"), std::exception);
}

TEST(ModelTest, InvalidDeviceThrows) {
  auto path = buildStandardNmsModel("yolo_invalid_dev.onnx");
  EXPECT_THROW(YOLOModel(path.string(), "tpu"), std::invalid_argument);
  std::filesystem::remove(path);
}

TEST(ModelTest, StandardNmsFP32SuppressesDuplicateKeepsDistinctClass) {
  auto path = buildStandardNmsModel("yolo_nms_fp32.onnx", false, true);
  YOLOModel model(path.string(), "cpu");

  cv::Mat img(640, 640, CV_8UC3, cv::Scalar(120, 120, 120));
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  model.predict(img, dets, timings, 0.25F, 0.45F, 300);

  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 2);
  EXPECT_NEAR(dets[0].conf, 0.92F, 1e-4F);
  EXPECT_EQ(dets[0].box.x_left, 260);
  EXPECT_EQ(dets[0].box.y_top, 280);
  EXPECT_EQ(dets[0].box.width, 120);
  EXPECT_EQ(dets[0].box.height, 80);
  EXPECT_EQ(dets[1].class_id, 4);
  EXPECT_NEAR(dets[1].conf, 0.85F, 1e-4F);

  std::filesystem::remove(path);
}

TEST(ModelTest, PureFP16StandardNmsModel) {
  auto path = buildStandardNmsModel("yolo_nms_fp16.onnx", true, false);
  YOLOModel model(path.string(), "cpu");

  cv::Mat img(640, 640, CV_8UC3, cv::Scalar(50, 50, 50));
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  model.predict(img, dets, timings, 0.25F, 0.45F, 300);

  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 2);
  EXPECT_NEAR(dets[0].conf, 0.92F, 5e-3F);
  EXPECT_EQ(dets[1].class_id, 4);

  std::filesystem::remove(path);
}

TEST(ModelTest, End2EndNmsFreeModel) {
  // Shape [1, 10, 6]: [x1, y1, x2, y2, score, class_id]
  const int n = 10;
  std::vector<float> vals(n * 6, 0.0F);
  // Detection 0: class 1, score 0.88
  vals[0] = 100.0F;
  vals[1] = 200.0F;
  vals[2] = 300.0F;
  vals[3] = 400.0F;
  vals[4] = 0.88F;
  vals[5] = 1.0F;
  // Detection 1: class 3, score 0.95 (should sort first)
  vals[6 + 0] = 10.0F;
  vals[6 + 1] = 20.0F;
  vals[6 + 2] = 110.0F;
  vals[6 + 3] = 120.0F;
  vals[6 + 4] = 0.95F;
  vals[6 + 5] = 3.0F;

  auto path = writeYoloSynthetic("yolo_end2end.onnx", {1, n, 6}, vals);
  YOLOModel model(path.string(), "cpu");

  cv::Mat img(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  model.predict(img, dets, timings, 0.25F, 0.45F, 300);

  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 3);
  EXPECT_NEAR(dets[0].conf, 0.95F, 1e-4F);
  EXPECT_EQ(dets[0].box.x_left, 10);
  EXPECT_EQ(dets[0].box.width, 100);
  EXPECT_EQ(dets[1].class_id, 1);
  EXPECT_EQ(dets[1].box.y_top, 200);

  std::filesystem::remove(path);
}

TEST(ModelTest, RealYolo11nIfPresent) {
#ifdef SOURCE_ROOT_YOLO
  const std::filesystem::path root(YOLO_XSTR(SOURCE_ROOT_YOLO));
#else
  const std::filesystem::path root(".");
#endif
  const auto model_path = root / "models" / "onnx" / "yolo11n.onnx";
  const auto labels_path = root / "assets" / "coco.names";
  const auto image_path = root / "assets" / "drone_street.jpg";

  if (!std::filesystem::exists(model_path) ||
      !std::filesystem::exists(image_path)) {
    GTEST_SKIP() << "Real yolo11n.onnx or drone_street.jpg not present.";
  }

  cv::Mat img = cv::imread(image_path.string());
  ASSERT_FALSE(img.empty());

  YOLOModel model(model_path.string(), "cpu", Provider::CPU, "",
                  labels_path.string());
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  model.predict(img, dets, timings, 0.25F, 0.45F, 300);

  ASSERT_GT(dets.size(), 0U);
  for (const auto &det : dets) {
    EXPECT_GT(det.conf, 0.0F);
    EXPECT_LE(det.conf, 1.0F);
    EXPECT_GE(det.class_id, 0);
    EXPECT_LT(det.class_id, 80);
    EXPECT_GT(det.box.width, 0);
    EXPECT_GT(det.box.height, 0);
  }
}

} // namespace yolo

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
