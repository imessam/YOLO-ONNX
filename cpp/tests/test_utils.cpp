#include "detection_cv.hpp"
#include "utils.hpp"
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace yolo {

TEST(UtilsTest, LetterboxPreservesAspectRatioAndTargetSize) {
  cv::Mat img(100, 200, CV_8UC3, cv::Scalar(255, 0, 0));
  cv::Mat out;
  LetterboxInfo info;
  letterBox(img, out, cv::Size(640, 640), info);

  EXPECT_EQ(out.cols, 640);
  EXPECT_EQ(out.rows, 640);
  EXPECT_NEAR(info.ratio, 3.2F, 1e-4F);
  EXPECT_NEAR(info.pad_x, 0.0F, 1e-3F);
  EXPECT_NEAR(info.pad_y, 160.0F, 1e-3F);

  // Top padding pixel should equal default gray (114, 114, 114)
  EXPECT_EQ(out.at<cv::Vec3b>(0, 100), cv::Vec3b(114, 114, 114));
  // Center pixel should be blue
  EXPECT_EQ(out.at<cv::Vec3b>(320, 320), cv::Vec3b(255, 0, 0));
}

TEST(UtilsTest, ScaleBoxFromLetterboxFloatAccuracyAndClamping) {
  LetterboxInfo info;
  info.ratio = 2.0F;
  info.pad_x = 0.0F;
  info.pad_y = 120.0F;

  const cv::Rect2f box =
      scaleBoxFromLetterbox(10.5F, 140.5F, 50.5F, 200.5F, info, 320, 200);
  EXPECT_NEAR(box.x, 5.25F, 1e-3F);
  EXPECT_NEAR(box.y, 10.25F, 1e-3F);
  EXPECT_NEAR(box.width, 20.0F, 1e-3F);
  EXPECT_NEAR(box.height, 30.0F, 1e-3F);

  const cv::Rect2f clipped =
      scaleBoxFromLetterbox(-50.0F, -10.0F, 900.0F, 900.0F, info, 320, 200);
  EXPECT_FLOAT_EQ(clipped.x, 0.0F);
  EXPECT_FLOAT_EQ(clipped.y, 0.0F);
  EXPECT_FLOAT_EQ(clipped.width, 320.0F);
  EXPECT_FLOAT_EQ(clipped.height, 200.0F);
}

TEST(UtilsTest, NmsSuppressesOverlappingBox) {
  std::vector<cv::Rect2f> boxes = {
      {10.0F, 10.0F, 50.0F, 50.0F},
      {12.0F, 12.0F, 50.0F, 50.0F}, // high IoU duplicate
      {200.0F, 200.0F, 40.0F, 40.0F},
  };
  std::vector<float> scores = {0.9F, 0.7F, 0.8F};
  std::vector<int> indices;
  nmsBoxes(boxes, scores, 0.25F, 0.45F, indices);

  ASSERT_EQ(indices.size(), 2U);
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(indices[1], 2);
}

TEST(UtilsTest, DrawDetectionsRendersBoxAndMask) {
  cv::Mat img(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  detectiondata::Detection det;
  det.conf = 0.9F;
  det.class_id = 0;
  det.box = detectiondata::BoundingBox(10, 10, 30, 30);
  cv::Mat m = cv::Mat::zeros(64, 64, CV_8UC1);
  m(cv::Rect(15, 15, 20, 20)).setTo(255);
  det.mask = detectiondata::maskFromCvMat(m);

  cv::Mat output;
  drawDetections(img, {det}, output, {"person"}, 42.0);
  EXPECT_EQ(output.size(), img.size());
  const cv::Vec3b px = output.at<cv::Vec3b>(25, 25);
  EXPECT_GT(px[0] + px[1] + px[2], 0);
}

} // namespace yolo

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
