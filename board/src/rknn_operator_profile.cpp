#include "rknn_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void fail(rknn_context ctx, const char* what, int ret) {
  std::fprintf(stderr, "%s failed: %d\n", what, ret);
  if (ctx != 0) rknn_destroy(ctx);
  std::exit(EXIT_FAILURE);
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s model.rknn\n", argv[0]);
    return EXIT_FAILURE;
  }

  rknn_context ctx = 0;
  int ret = rknn_init(&ctx, argv[1], 0, RKNN_FLAG_COLLECT_PERF_MASK, nullptr);
  if (ret != RKNN_SUCC) fail(ctx, "rknn_init", ret);

  rknn_sdk_version version{};
  ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(version));
  if (ret != RKNN_SUCC) fail(ctx, "RKNN_QUERY_SDK_VERSION", ret);
  std::printf("MODEL: %s\nAPI: %s\nDRV: %s\n", argv[1], version.api_version,
              version.drv_version);

  rknn_input_output_num io_num{};
  ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN_SUCC) fail(ctx, "RKNN_QUERY_IN_OUT_NUM", ret);

  std::vector<rknn_tensor_attr> input_attrs(io_num.n_input);
  std::vector<std::vector<unsigned char>> input_buffers(io_num.n_input);
  std::vector<rknn_input> inputs(io_num.n_input);
  for (uint32_t i = 0; i < io_num.n_input; ++i) {
    input_attrs[i] = {};
    input_attrs[i].index = i;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attrs[i],
                     sizeof(input_attrs[i]));
    if (ret != RKNN_SUCC) fail(ctx, "RKNN_QUERY_INPUT_ATTR", ret);

    // Runtime converts a normal NHWC uint8 image to the model's internal input.
    input_buffers[i].assign(input_attrs[i].n_elems, 0);
    inputs[i] = {};
    inputs[i].index = i;
    inputs[i].buf = input_buffers[i].data();
    inputs[i].size = input_buffers[i].size();
    inputs[i].type = RKNN_TENSOR_UINT8;
    inputs[i].fmt = RKNN_TENSOR_NHWC;
    inputs[i].pass_through = 0;
  }

  ret = rknn_inputs_set(ctx, io_num.n_input, inputs.data());
  if (ret != RKNN_SUCC) fail(ctx, "rknn_inputs_set", ret);

  for (int i = 0; i < 5; ++i) {
    ret = rknn_run(ctx, nullptr);
    if (ret != RKNN_SUCC) fail(ctx, "warmup rknn_run", ret);
  }
  ret = rknn_run(ctx, nullptr);
  if (ret != RKNN_SUCC) fail(ctx, "profile rknn_run", ret);

  std::vector<rknn_output> outputs(io_num.n_output);
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    outputs[i] = {};
    outputs[i].index = i;
    outputs[i].want_float = 0;
    outputs[i].is_prealloc = 0;
  }
  ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
  if (ret != RKNN_SUCC) fail(ctx, "rknn_outputs_get", ret);

  rknn_perf_run perf_run{};
  ret = rknn_query(ctx, RKNN_QUERY_PERF_RUN, &perf_run, sizeof(perf_run));
  if (ret == RKNN_SUCC)
    std::printf("RKNN_QUERY_PERF_RUN: %lld us\n",
                static_cast<long long>(perf_run.run_duration));

  rknn_perf_detail detail{};
  ret = rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail));
  if (ret != RKNN_SUCC) fail(ctx, "RKNN_QUERY_PERF_DETAIL", ret);
  std::printf("\n===== RKNN PER-OP DETAIL =====\n%.*s\n",
              static_cast<int>(detail.data_len), detail.perf_data);

  rknn_outputs_release(ctx, io_num.n_output, outputs.data());
  rknn_destroy(ctx);
  return EXIT_SUCCESS;
}
