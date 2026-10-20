// Official YOLO11 RKNN pure-performance benchmark
// Measures ONLY rknn_run() latency.
//
// Excludes:
//   - image loading
//   - resize / letterbox
//   - rknn_inputs_set timing
//   - rknn_outputs_get
//   - postprocess / NMS
//   - drawing / saving
//
// Usage:
//   ./yolo11_official_benchmark <model.rknn> [loops] [warmup]
//
// Examples:
//   ./yolo11_official_benchmark model/official_yolo11n_int8.rknn 200 20
//   ./yolo11_official_benchmark model/official_yolo11n_fp.rknn   200 20

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include <chrono>
#include <vector>
#include <algorithm>
#include <numeric>

#include "rknn_api.h"
#include "file_utils.h"

static double percentile_ms(std::vector<double> values, double p)
{
    if (values.empty()) return 0.0;

    std::sort(values.begin(), values.end());

    double pos = (p / 100.0) * (values.size() - 1);
    size_t lo = static_cast<size_t>(pos);
    size_t hi = lo + 1;

    if (hi >= values.size())
        return values[lo];

    double frac = pos - lo;
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

static const char* tensor_type_name(rknn_tensor_type type)
{
    switch (type)
    {
        case RKNN_TENSOR_FLOAT32: return "FP32";
        case RKNN_TENSOR_FLOAT16: return "FP16";
        case RKNN_TENSOR_INT8:    return "INT8";
        case RKNN_TENSOR_UINT8:   return "UINT8";
        case RKNN_TENSOR_INT16:   return "INT16";
        case RKNN_TENSOR_UINT16:  return "UINT16";
        case RKNN_TENSOR_INT32:   return "INT32";
        case RKNN_TENSOR_UINT32:  return "UINT32";
        default:                  return "UNKNOWN";
    }
}

static const char* tensor_fmt_name(rknn_tensor_format fmt)
{
    switch (fmt)
    {
        case RKNN_TENSOR_NCHW: return "NCHW";
        case RKNN_TENSOR_NHWC: return "NHWC";
        default:               return "UNDEFINED";
    }
}

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 4)
    {
        printf("Usage:\n");
        printf("  %s <model.rknn> [loops] [warmup]\n", argv[0]);
        printf("\nExamples:\n");
        printf("  %s model/official_yolo11n_int8.rknn 200 20\n", argv[0]);
        printf("  %s model/official_yolo11n_fp.rknn   200 20\n", argv[0]);
        return -1;
    }

    const char* model_path = argv[1];
    int loops = 200;
    int warmup = 20;

    if (argc >= 3) loops = atoi(argv[2]);
    if (argc >= 4) warmup = atoi(argv[3]);

    if (loops <= 0 || warmup < 0)
    {
        printf("Invalid loops/warmup.\n");
        return -1;
    }

    int ret = 0;
    char* model_data = NULL;
    int model_size = 0;
    rknn_context ctx = 0;

    rknn_input_output_num io_num;
    memset(&io_num, 0, sizeof(io_num));

    rknn_tensor_attr input_attr;
    memset(&input_attr, 0, sizeof(input_attr));

    rknn_input input;
    memset(&input, 0, sizeof(input));

    unsigned char* input_buf = NULL;

    std::vector<double> times_ms;
    times_ms.reserve(loops);

    model_size = read_data_from_file(model_path, &model_data);

    if (model_data == NULL || model_size <= 0)
    {
        printf("Failed to load RKNN model: %s\n", model_path);
        ret = -1;
        goto out;
    }

    ret = rknn_init(&ctx, model_data, model_size, 0, NULL);

    free(model_data);
    model_data = NULL;

    if (ret < 0)
    {
        printf("rknn_init failed, ret=%d\n", ret);
        goto out;
    }

    ret = rknn_query(
        ctx,
        RKNN_QUERY_IN_OUT_NUM,
        &io_num,
        sizeof(io_num));

    if (ret != RKNN_SUCC)
    {
        printf("RKNN_QUERY_IN_OUT_NUM failed, ret=%d\n", ret);
        goto out;
    }

    if (io_num.n_input != 1)
    {
        printf("Expected 1 input, got %d\n", io_num.n_input);
        ret = -1;
        goto out;
    }

    input_attr.index = 0;

    ret = rknn_query(
        ctx,
        RKNN_QUERY_INPUT_ATTR,
        &input_attr,
        sizeof(input_attr));

    if (ret != RKNN_SUCC)
    {
        printf("RKNN_QUERY_INPUT_ATTR failed, ret=%d\n", ret);
        goto out;
    }

    printf("\n============================================================\n");
    printf("RKNN PURE RUN BENCHMARK\n");
    printf("============================================================\n");
    printf("model        : %s\n", model_path);
    printf("loops        : %d\n", loops);
    printf("warmup       : %d\n", warmup);
    printf("input count  : %d\n", io_num.n_input);
    printf("output count : %d\n", io_num.n_output);
    printf("\nInput tensor:\n");
    printf("  name       : %s\n", input_attr.name);
    printf("  type       : %s\n", tensor_type_name(input_attr.type));
    printf("  fmt        : %s\n", tensor_fmt_name(input_attr.fmt));
    printf("  dims       : [%d, %d, %d, %d]\n",
           input_attr.dims[0],
           input_attr.dims[1],
           input_attr.dims[2],
           input_attr.dims[3]);
    printf("  n_elems    : %d\n", input_attr.n_elems);
    printf("  size       : %d bytes\n", input_attr.size);
    printf("============================================================\n");

    {
        int width = 0;
        int height = 0;
        int channel = 0;

        if (input_attr.fmt == RKNN_TENSOR_NCHW)
        {
            channel = input_attr.dims[1];
            height  = input_attr.dims[2];
            width   = input_attr.dims[3];
        }
        else
        {
            height  = input_attr.dims[1];
            width   = input_attr.dims[2];
            channel = input_attr.dims[3];
        }

        size_t input_bytes =
            static_cast<size_t>(width) *
            static_cast<size_t>(height) *
            static_cast<size_t>(channel);

        input_buf = (unsigned char*)malloc(input_bytes);

        if (input_buf == NULL)
        {
            printf("malloc input buffer failed.\n");
            ret = -1;
            goto out;
        }

        memset(input_buf, 114, input_bytes);

        input.index = 0;
        input.buf = input_buf;
        input.size = input_bytes;
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        input.pass_through = 0;

        ret = rknn_inputs_set(
            ctx,
            io_num.n_input,
            &input);

        if (ret < 0)
        {
            printf("rknn_inputs_set failed, ret=%d\n", ret);
            goto out;
        }
    }

    printf("\nWarming up...\n");

    for (int i = 0; i < warmup; ++i)
    {
        ret = rknn_run(ctx, NULL);

        if (ret < 0)
        {
            printf("Warmup rknn_run failed at %d, ret=%d\n", i, ret);
            goto out;
        }
    }

    printf("Benchmarking rknn_run() only...\n");

    for (int i = 0; i < loops; ++i)
    {
        auto t0 = std::chrono::steady_clock::now();

        ret = rknn_run(ctx, NULL);

        auto t1 = std::chrono::steady_clock::now();

        if (ret < 0)
        {
            printf("rknn_run failed at loop %d, ret=%d\n", i, ret);
            goto out;
        }

        double elapsed_ms =
            std::chrono::duration<double, std::milli>(
                t1 - t0).count();

        times_ms.push_back(elapsed_ms);
    }

    {
        double sum_ms =
            std::accumulate(times_ms.begin(), times_ms.end(), 0.0);

        double avg_ms =
            sum_ms / static_cast<double>(times_ms.size());

        double min_ms =
            *std::min_element(times_ms.begin(), times_ms.end());

        double max_ms =
            *std::max_element(times_ms.begin(), times_ms.end());

        double fps =
            avg_ms > 0.0 ? 1000.0 / avg_ms : 0.0;

        printf("\n============================================================\n");
        printf("PURE RKNN RUN RESULT\n");
        printf("============================================================\n");
        printf("loops              : %d\n", loops);
        printf("average latency    : %.3f ms\n", avg_ms);
        printf("min latency        : %.3f ms\n", min_ms);
        printf("P50 latency        : %.3f ms\n", percentile_ms(times_ms, 50.0));
        printf("P90 latency        : %.3f ms\n", percentile_ms(times_ms, 90.0));
        printf("P95 latency        : %.3f ms\n", percentile_ms(times_ms, 95.0));
        printf("P99 latency        : %.3f ms\n", percentile_ms(times_ms, 99.0));
        printf("max latency        : %.3f ms\n", max_ms);
        printf("--------------------------------------------\n");
        printf("pure rknn_run FPS  : %.2f\n", fps);
        printf("============================================================\n");
    }

out:
    if (input_buf != NULL)
    {
        free(input_buf);
        input_buf = NULL;
    }

    if (model_data != NULL)
    {
        free(model_data);
        model_data = NULL;
    }

    if (ctx != 0)
    {
        rknn_destroy(ctx);
        ctx = 0;
    }

    return ret;
}
