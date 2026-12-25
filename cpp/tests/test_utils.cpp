#include "detection_cv.hpp"
#include "utils.hpp"
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace yolo {

TEST(UtilsTest, LetterboxPreservesAspectRatioAndTargetSize) {
  const cv::Mat img(100, 200, CV_8UC3, cv::Scalar(255, 0, 0));
  const auto res = YoloUtils::letterBox(img, cv::Size(640, 640));
  ASSERT_TRUE(res.has_value());
  const cv::Mat &out = res->image;
  const LetterboxInfo &info = res->info;

  EXPECT_EQ(out.cols, 640);
  EXPECT_EQ(out.rows, 640);
  EXPECT_NEAR(info.ratio, 3.2F, 1e-4F);
  EXPECT_NEAR(info.pad_x, 0.0F, 1e-3F);
  EXPECT_NEAR(info.pad_y, 160.0F, 1e-3F);

  EXPECT_EQ(out.at<cv::Vec3b>(0, 100), cv::Vec3b(114, 114, 114));
  EXPECT_EQ(out.at<cv::Vec3b>(320, 320), cv::Vec3b(255, 0, 0));
}

TEST(UtilsTest, ScaleBoxFromLetterboxFloatAccuracyAndClamping) {
  LetterboxInfo info;
  info.ratio = 2.0F;
  info.pad_x = 0.0F;
  info.pad_y = 120.0F;

  const cv::Rect2f box =
      YoloUtils::scaleBoxFromLetterbox(10.5F, 140.5F, 50.5F, 200.5F, info, 320,
                                       200);
  EXPECT_NEAR(box.x, 5.25F, 1e-3F);
  EXPECT_NEAR(box.y, 10.25F, 1e-3F);
  EXPECT_NEAR(box.width, 20.0F, 1e-3F);
  EXPECT_NEAR(box.height, 30.0F, 1e-3F);

  const cv::Rect2f clipped = YoloUtils::scaleBoxFromLetterbox(
      -50.0F, -10.0F, 900.0F, 900.0F, info, 320, 200);
  EXPECT_FLOAT_EQ(clipped.x, 0.0F);
  EXPECT_FLOAT_EQ(clipped.y, 0.0F);
  EXPECT_FLOAT_EQ(clipped.width, 320.0F);
  EXPECT_FLOAT_EQ(clipped.height, 200.0F);
}

TEST(UtilsTest, NmsSuppressesOverlappingBox) {
  const std::vector<cv::Rect2f> boxes = {
      {10.0F, 10.0F, 50.0F, 50.0F},
      {12.0F, 12.0F, 50.0F, 50.0F},
      {200.0F, 200.0F, 40.0F, 40.0F},
  };
  const std::vector<float> scores = {0.9F, 0.7F, 0.8F};
  const std::vector<int> indices =
      YoloUtils::nmsBoxes(boxes, scores, 0.25F, 0.45F);

  ASSERT_EQ(indices.size(), 2U);
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(indices[1], 2);
}

TEST(UtilsTest, DrawDetectionsRendersBoxAndMask) {
  const cv::Mat img(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  detectiondata::Detection det;
  det.conf = 0.9F;
  det.class_id = 0;
  det.box = detectiondata::BoundingBox(10, 10, 30, 30);
  cv::Mat mask = cv::Mat::zeros(64, 64, CV_8UC1);
  mask(cv::Rect(15, 15, 20, 20)).setTo(255);
  const auto mask_res = detectiondata::DetectionCv::maskFromCvMat(mask);
  ASSERT_TRUE(mask_res.has_value());
  det.mask = *mask_res;

  const auto output_res =
      YoloUtils::drawDetections(img, {det}, {"person"}, 42.0);
  ASSERT_TRUE(output_res.has_value());
  EXPECT_EQ(output_res->size(), img.size());
  const cv::Vec3b pixel = output_res->at<cv::Vec3b>(25, 25);
  EXPECT_GT(pixel[0] + pixel[1] + pixel[2], 0);
}

} // namespace yolo

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
