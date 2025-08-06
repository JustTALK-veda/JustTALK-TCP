#include "detect.h"

namespace detect
{
    static const char* class_names[] = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"
    };

    static cv::Scalar colors[] = {
        cv::Scalar(244, 67, 54),
        cv::Scalar(233, 30, 99),
        cv::Scalar(156, 39, 176),
        cv::Scalar(103, 58, 183),
        cv::Scalar(63, 81, 181),
        cv::Scalar(33, 150, 243),
        cv::Scalar(3, 169, 244),
        cv::Scalar(0, 188, 212),
        cv::Scalar(0, 150, 136),
        cv::Scalar(76, 175, 80),
        cv::Scalar(139, 195, 74),
        cv::Scalar(205, 220, 57),
        cv::Scalar(255, 235, 59),
        cv::Scalar(255, 193, 7),
        cv::Scalar(255, 152, 0),
        cv::Scalar(255, 87, 34),
        cv::Scalar(121, 85, 72),
        cv::Scalar(158, 158, 158),
        cv::Scalar(96, 125, 139)
    };



    static inline float intersection_area(const Object& a, const Object& b)
    {
        cv::Rect_<float> inter = a.rect & b.rect;
        return inter.area();
    }

    static void qsort_descent_inplace(std::vector<Object>& objects, int left, int right)
    {
        int i = left;
        int j = right;
        float p = objects[(left + right) / 2].prob;

        while (i <= j)
        {
            while (objects[i].prob > p)
                i++;

            while (objects[j].prob < p)
                j--;

            if (i <= j)
            {
                // swap
                std::swap(objects[i], objects[j]);

                i++;
                j--;
            }
        }

        // #pragma omp parallel sections
        {
            // #pragma omp section
            {
                if (left < j) qsort_descent_inplace(objects, left, j);
            }
            // #pragma omp section
            {
                if (i < right) qsort_descent_inplace(objects, i, right);
            }
        }
    }

    static void qsort_descent_inplace(std::vector<Object>& objects)
    {
        if (objects.empty())
            return;

        qsort_descent_inplace(objects, 0, objects.size() - 1);
    }

    static void nms_sorted_bboxes(const std::vector<Object>& objects, std::vector<int>& picked, float nms_threshold, bool agnostic = false)
    {
        picked.clear();

        const int n = objects.size();

        std::vector<float> areas(n);
        for (int i = 0; i < n; i++)
        {
            areas[i] = objects[i].rect.area();
        }

        for (int i = 0; i < n; i++)
        {
            const Object& a = objects[i];

            int keep = 1;
            for (int j = 0; j < (int)picked.size(); j++)
            {
                const Object& b = objects[picked[j]];

                if (!agnostic && a.label != b.label)
                    continue;

                // intersection over union
                float inter_area = intersection_area(a, b);
                float union_area = areas[i] + areas[picked[j]] - inter_area;
                // float IoU = inter_area / union_area
                if (inter_area / union_area > nms_threshold)
                    keep = 0;
            }

            if (keep)
                picked.push_back(i);
        }
    }

    static inline float sigmoid(float x)
    {
        return 1.0f / (1.0f + expf(-x));
    }

    static void generate_proposals(const ncnn::Mat& pred, int stride, const ncnn::Mat& in_pad, float prob_threshold, std::vector<Object>& objects)
    {
        const int w = in_pad.w; // 384
        const int h = in_pad.h; // 640

        const int num_grid_x = w / stride;
        const int num_grid_y = h / stride;

        // ncnn::Mat pred_reshape = pred.reshape(pred.h, pred.w);
        const int reg_max_1 = 16;
        const int num_class = pred.w - reg_max_1 * 4; // number of classes. 80 for COCO

        for (int y = 0; y < num_grid_y; y++)
        {
            for (int x = 0; x < num_grid_x; x++)
            {
                // const ncnn::Mat pred_grid = pred_reshape.row_range(y * num_grid_x + x, 1);
                const ncnn::Mat pred_grid = pred.row_range(y * num_grid_x + x, 1);


                // find label with max score
                int label = -1;
                float score = -FLT_MAX;
                {
                    const ncnn::Mat pred_score = pred_grid.range(reg_max_1 * 4, num_class);

                    for (int k = 0; k < num_class; k++)
                    {
                        float s = pred_score[k];
                        if (s > score)
                        {
                            label = k;
                            score = s;
                        }
                    }

                    score = sigmoid(score);
                }

                if (score >= prob_threshold)
                {
                    ncnn::Mat pred_bbox = pred_grid.range(0, reg_max_1 * 4).reshape(reg_max_1, 4);

                    {
                        ncnn::Layer* softmax = ncnn::create_layer("Softmax");

                        ncnn::ParamDict pd;
                        pd.set(0, 1); // axis
                        pd.set(1, 1);
                        softmax->load_param(pd);

                        ncnn::Option opt;
                        opt.num_threads = 1;
                        opt.use_packing_layout = false;

                        softmax->create_pipeline(opt);

                        softmax->forward_inplace(pred_bbox, opt);

                        softmax->destroy_pipeline(opt);

                        delete softmax;
                    }

                    float pred_ltrb[4];
                    for (int k = 0; k < 4; k++)
                    {
                        float dis = 0.f;
                        const float* dis_after_sm = pred_bbox.row(k);
                        for (int l = 0; l < reg_max_1; l++)
                        {
                            dis += l * dis_after_sm[l];
                        }

                        pred_ltrb[k] = dis * stride;
                    }

                    float pb_cx = (x + 0.5f) * stride;
                    float pb_cy = (y + 0.5f) * stride;

                    float x0 = pb_cx - pred_ltrb[0];
                    float y0 = pb_cy - pred_ltrb[1];
                    float x1 = pb_cx + pred_ltrb[2];
                    float y1 = pb_cy + pred_ltrb[3];

                    Object obj;
                    obj.rect.x = x0;
                    obj.rect.y = y0;
                    obj.rect.width = x1 - x0;
                    obj.rect.height = y1 - y0;
                    obj.label = label;
                    obj.prob = score;

                    objects.push_back(obj);
                }
            }
        }
    }

    static void generate_proposals(const ncnn::Mat& pred, const std::vector<int>& strides, const ncnn::Mat& in_pad, float prob_threshold, std::vector<Object>& objects)
    {
        const int w = in_pad.w;
        const int h = in_pad.h;

        int pred_row_offset = 0;
        for (size_t i = 0; i < strides.size(); i++)
        {
            const int stride = strides[i];

            const int num_grid_x = w / stride;
            const int num_grid_y = h / stride;
            const int num_grid = num_grid_x * num_grid_y;

            generate_proposals(pred.row_range(pred_row_offset, num_grid), stride, in_pad, prob_threshold, objects);
            pred_row_offset += num_grid;
        }
    }

    int load_yolo11(ncnn::Net& yolo11, char* model_path)
    {
        yolo11.opt.use_vulkan_compute = true;
        // yolo11.opt.use_bf16_storage = true;

        std::string paramfile = std::string(model_path) + "model.ncnn.param";
        std::string binfile = std::string(model_path) + "model.ncnn.bin";

        yolo11.load_param(paramfile.c_str());
        yolo11.load_model(binfile.c_str());
        yolo11.opt.vulkan_device_index = 0;

        std::cout << "Using Vulkan device index: " << yolo11.opt.vulkan_device_index << std::endl;

        return 0;
    }

    int detect_yolo11(ncnn::Net& yolo11, cv::Mat& frame, std::vector<int>& metadata, float prob_threshold, float nms_threshold)
    {
        std::vector<Object> objects;
        
        if (frame.empty())
        {
            fprintf(stderr, "[detect_yolo11] empty frame\n");
            return -1;
        }
        
        int img_w = frame.cols;
        int img_h = frame.rows;

        const int target_size = 640;

        // ultralytics/cfg/models/v8/yolo11.yaml
        std::vector<int> strides(3);
        strides[0] = 8;
        strides[1] = 16;
        strides[2] = 32;
        const int max_stride = 32;

        // letterbox pad to multiple of max_stride
        int w = img_w;
        int h = img_h;
        float scale = 1.f;
        if (w > h)
        {
            scale = (float)target_size / w;
            w = target_size;
            h = h * scale;
        }
        else
        {
            scale = (float)target_size / h;
            h = target_size;
            w = w * scale;
        }

        ncnn::Mat in;
        ncnn::Mat out;
        ncnn::Mat in_pad;
        
        int hpad = (h + max_stride - 1) / max_stride * max_stride - h;
        int wpad = (w + max_stride - 1) / max_stride * max_stride - w;
        const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
        
        in = ncnn::Mat::from_pixels_resize(frame.data, ncnn::Mat::PIXEL_BGR2RGB, img_w, img_h, w, h);
        ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);
        in_pad.substract_mean_normalize(0, norm_vals);
        
        ncnn::Extractor ex = yolo11.create_extractor();
        ex.input("in0", in_pad);
        ex.extract("out0", out);

        std::vector<Object> proposals;
        generate_proposals(out, strides, in_pad, prob_threshold, proposals);
        // sort all proposals by score from highest to lowest
        qsort_descent_inplace(proposals);

        // apply nms with nms_threshold
        std::vector<int> picked;
        nms_sorted_bboxes(proposals, picked, nms_threshold);

        int count = picked.size();

        metadata.clear();
        objects.resize(count);
        for (int i = 0; i < count; i++)
        {
            objects[i] = proposals[picked[i]];
            if (objects[i].label != 0) continue;

            // adjust offset to original unpadded
            float x0 = (objects[i].rect.x - (wpad / 2)) / scale;
            float y0 = (objects[i].rect.y - (hpad / 2)) / scale;
            float x1 = (objects[i].rect.x + objects[i].rect.width - (wpad / 2)) / scale;
            float y1 = (objects[i].rect.y + objects[i].rect.height - (hpad / 2)) / scale;

            // clip
            x0 = std::max(std::min(x0, (float)(img_w - 1)), 0.f);
            y0 = std::max(std::min(y0, (float)(img_h - 1)), 0.f);
            x1 = std::max(std::min(x1, (float)(img_w - 1)), 0.f);
            y1 = std::max(std::min(y1, (float)(img_h - 1)), 0.f);

            // objects[i].rect.x = x0;
            // objects[i].rect.y = y0;
            // objects[i].rect.width = x1 - x0;
            // objects[i].rect.height = y1 - y0;

            // std::vector<float> object_metadata = {
            //     x0,
            //     y0,
            //     x1 - x0,
            //     y1 - y0
            // };
            // metadata.push_back(object_metadata);

            metadata.push_back(static_cast<int>((x0 + x1) / 2)); // center x
            metadata.push_back(static_cast<int>((y0 + y1) / 2)); // center y
            metadata.push_back(static_cast<int>(x1 - x0)); // width
            metadata.push_back(static_cast<int>(y1 - y0)); // height
        }
        return 0;
    }

    static void draw_objects(cv::Mat& bgr, const std::vector<Object>& objects, const std::vector<double> time_info)
    {


        // cv::Mat image = bgr.clone();
        char fps_text[64];

        for (size_t i = 0; i < objects.size(); i++)
        {
            const Object& obj = objects[i];

            if (obj.label != 0) continue;

            const cv::Scalar& color = colors[i % 19];

            #ifdef ENABLE_GDB
                fprintf(stderr, "%d = %.5f at %.2f %.2f %.2f x %.2f\n", obj.label, obj.prob,
                    obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height);
            #endif

            fprintf(stderr, "Metadata\n\tcenter point : (%.2f, %.2f)\n\twidth : %.2f\n\theight : %.2f\n\n", obj.rect.x + obj.rect.width / 2, obj.rect.y + obj.rect.height / 2, obj.rect.width, obj.rect.height);
            
            cv::rectangle(bgr, obj.rect, color);
            cv::Point center(obj.rect.x + obj.rect.width / 2, obj.rect.y + obj.rect.height / 2);
            cv::circle(bgr, center, 10, cv::Scalar(255, 0, 255), -1);

            char text[256];
            sprintf(text, "%s %.1f%%", class_names[obj.label], obj.prob * 100);

            int baseLine = 0;
            cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

            int x = obj.rect.x;
            int y = obj.rect.y - label_size.height - baseLine;
            if (y < 0)
                y = 0;
            if (x + label_size.width > bgr.cols)
                x = bgr.cols - label_size.width;

            cv::rectangle(bgr, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                        cv::Scalar(255, 255, 255), -1);

            cv::putText(bgr, text, cv::Point(x, y + label_size.height),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
        }
        // print inference time, postprocess time and fps
        {
            char inf_text[64];
            char pp_text[64];
            char fps_text[64];
            sprintf(inf_text, "Inference: %.2f ms", time_info[0]);
            sprintf(pp_text,   "Postprocess: %.2f ms", time_info[1]);
            sprintf(fps_text,   "FPS: %.2f",           time_info[2]);

            int font = cv::FONT_HERSHEY_SIMPLEX;
            double scale = 0.7;
            int thickness = 2;
            cv::Scalar color(0, 255, 0);

            cv::putText(bgr, inf_text, cv::Point(10, 30), font, scale, color, thickness);
            cv::putText(bgr, pp_text,  cv::Point(10, 60), font, scale, color, thickness);
            cv::putText(bgr, fps_text, cv::Point(10, 90), font, scale, color, thickness);
        }

        // cv::namedWindow("detecting", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("detecting", cv::WINDOW_NORMAL);

        cv::imshow("detecting", bgr);
    }

    void filterIdenticalObjects(std::vector<int>& rect_data, int frame_width, double overlap_threshold)
    {
        const int NUM_OVERLAP = 2;
        std::vector<std::pair<float, float>> roi;
        std::vector<int> filtered_rect_data;
        std::vector<bool> is_used(rect_data.size() / 4, false);
        std::vector<bool> select_L_in_roi(NUM_OVERLAP, false);

        for (size_t i=0; i<NUM_OVERLAP; i++)
        {
            roi.push_back(std::make_pair((i+1)*frame_width - frame_width * overlap_threshold, (i+1)*frame_width));
            roi.push_back(std::make_pair((i+1)*frame_width, (i+1)*frame_width + frame_width * overlap_threshold));
        }

        for (size_t i1 = 0; i1 < rect_data.size(); i1 += 4)
        {
            float x1 = rect_data[i1];
            
            if (is_used[i1 / 4])
            {
                // If this rectangle is already used, skip it
                continue;
            }

            bool is_in_roi = false;
            int roi_index = -1;
            for(size_t j1=0; j1<roi.size(); j1+=2) // j1 : 0, 2
            {
                // check if the x1 is in roi
                if (x1 >= roi[j1].first && x1 <= roi[j1].second)
                {
                    is_in_roi = true;
                    roi_index = j1;
                    break;
                }
            }

            if (!is_in_roi)
            {
                #ifdef DEBUG
                    fprintf(stderr, "\t[filterIdenticalObjects] Rectangle %d is not in any ROI: (%d, %d, %d, %d)\n", i1/4, rect_data[i1], rect_data[i1+1], rect_data[i1+2], rect_data[i1+3]);
                #endif
                // If not in roi, add the rectangle to the filtered list
                filtered_rect_data.push_back(rect_data[i1]);
                filtered_rect_data.push_back(rect_data[i1+1]);
                filtered_rect_data.push_back(rect_data[i1+2]);
                filtered_rect_data.push_back(rect_data[i1+3]);

                is_used[i1 / 4] = true; // Mark this rectangle as used
                continue;
            } 
            else
            {
                #ifdef DEBUG
                    fprintf(stderr, "[filter]\tRectangle %d is in ROI %d: (%d, %d, %d, %d)\n", i1/4, roi_index, rect_data[i1], rect_data[i1+1], rect_data[i1+2], rect_data[i1+3]);
                #endif

                bool found_overlap = false;
                // If in roi, check for overlap with other rectangles
                for (int i2=0; i2<rect_data.size(); i2+=4)
                {
                    if (i2 == i1) continue; // skip the current rectangle

                    float x2 = rect_data[i2]; // x-coordinate of the other rectangle

                    // Check if the second rectangle overlaps with the first rectangle
                    if (x2 >= roi[roi_index + 1].first && x2 <= roi[roi_index + 1].second)
                    {
                        #ifdef DEBUG
                            fprintf(stderr, "[filter]\t\tRectangle %d overlaps with Rectangle %d\n", i1/4, i2/4);
                        #endif

                        float gap_x1 = abs(frame_width * (roi_index/2+1) - x1);
                        float gap_x2 = abs(frame_width * (roi_index/2+1) - x2);

                        if (gap_x1 < gap_x2)
                        {
                            // If the first rectangle is closer to the center of the ROI, keep it
                            filtered_rect_data.push_back(rect_data[i1]);
                            filtered_rect_data.push_back(rect_data[i1+1]);
                            filtered_rect_data.push_back(rect_data[i1+2]);
                            filtered_rect_data.push_back(rect_data[i1+3]);
                        }
                        else
                        {
                            // If the second rectangle is closer to the center of the ROI, keep it
                            filtered_rect_data.push_back(rect_data[i2]);
                            filtered_rect_data.push_back(rect_data[i2+1]);
                            filtered_rect_data.push_back(rect_data[i2+2]);
                            filtered_rect_data.push_back(rect_data[i2+3]);
                        }   

                        #ifdef DEBUG
                            fprintf(stderr, "[filter]\t\tKeeping Rectangle %d\n", i2/4);
                        #endif
                        
                        is_used[i1 / 4] = true; // Mark the first rectangle as used
                        is_used[i2 / 4] = true; // Mark the second rectangle as used
                        found_overlap = true;
                        break; // there is only one rectangle in the same ROI, so break
                    }
                }

                if (!found_overlap)
                {
                    #ifdef DEBUG
                        fprintf(stderr, "[filter]\t\tNo overlap found for Rectangle %d\n", i1/4);
                    #endif
                    // If no overlap found, add the rectangle to the filtered list
                    filtered_rect_data.push_back(rect_data[i1]);
                    filtered_rect_data.push_back(rect_data[i1+1]);
                    filtered_rect_data.push_back(rect_data[i1+2]);
                    filtered_rect_data.push_back(rect_data[i1+3]);
                    is_used[i1 / 4] = true; // Mark this rectangle as used
                }
            }
        }
        
        rect_data = filtered_rect_data;
    }
} // namespace detect