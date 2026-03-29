#include "depth_probe.h"
#include "utils/gst_utils.h"
#include <iostream>

bool DepthProbeHandler::should_debug() const {
    return config.debug.enabled &&
           ((call_idx <= config.debug.initial_frames) ||
            (call_idx % config.debug.periodic_interval == 0));
}

bool DepthProbeHandler::ensure_buffer_writable(GstPadProbeInfo* info) {
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buf) return false;

    if (!gst_buffer_is_writable(buf)) {
        GstBuffer* wbuf = gst_buffer_make_writable(buf);
        if (!wbuf) return false;
        GST_PAD_PROBE_INFO_DATA(info) = wbuf;
    }
    return true;
}

NvBufSurface* DepthProbeHandler::map_buffer(GstBuffer* buf, GstMapInfo& map_info) {
    if (!gst_buffer_map(buf, &map_info, GST_MAP_READ)) {
        return nullptr;
    }
    return (NvBufSurface*)map_info.data;
}

bool DepthProbeHandler::validate_surface(NvBufSurface* surface, bool debug) {
    if (!surface) return false;

    if (debug) {
        std::cout << "\n[DEPTH/CUDA] call #" << call_idx
                  << " memType=" << (int)surface->memType
                  << " numFilled=" << surface->numFilled
                  << " batchSize=" << surface->batchSize
                  << "\n";
    }

    return surface->memType == NVBUF_MEM_CUDA_DEVICE;
}

// Extract depth tensor from NvDsInferTensorMeta.
bool DepthProbeHandler::extract_depth_tensor(
    NvDsFrameMeta* frame_meta,
    DepthTensorInfo& out_info,
    bool debug)
{
    NvDsInferTensorMeta* tmeta = find_tensor_meta_for_uid(
        frame_meta, config.infer.gie_uid);

    if (!tmeta) {
        if (debug) {
            std::cout << "[DEPTH] frame=" << frame_meta->frame_num
                      << " no NvDsInferTensorMeta for uid="
                      << config.infer.gie_uid << "\n";
        }
        return false;
    }

    int li = find_layer_index(tmeta, config.infer.output_layer);
    if (li < 0) {
        if (debug) {
            std::cout << "[DEPTH] frame=" << frame_meta->frame_num
                      << " layer '" << config.infer.output_layer << "' not found\n";
            std::cout << "[DEPTH] Available layers: ";
            for (unsigned i = 0; i < tmeta->num_output_layers; ++i) {
                std::cout << "'" << (tmeta->output_layers_info[i].layerName ? tmeta->output_layers_info[i].layerName : "null") << "' ";
            }
            std::cout << "\n";
        }
        return false;
    }

    NvDsInferLayerInfo& layer = tmeta->output_layers_info[li];

    if (layer.dataType != NvDsInferDataType::FLOAT) {
        if (debug) {
            std::cout << "[DEPTH] frame=" << frame_meta->frame_num
                      << " depth dtype not FLOAT\n";
        }
        return false;
    }

    void* depth_dev_void = (tmeta->out_buf_ptrs_dev ?
                            tmeta->out_buf_ptrs_dev[li] : nullptr);
    if (!depth_dev_void) {
        if (debug) {
            std::cout << "[DEPTH] frame=" << frame_meta->frame_num
                      << " no out_buf_ptrs_dev\n";
        }
        return false;
    }

    int H = 0, W = 0;
    if (layer.inferDims.numDims >= 2) {
        H = layer.inferDims.d[layer.inferDims.numDims - 2];
        W = layer.inferDims.d[layer.inferDims.numDims - 1];
    }

    if (H <= 0 || W <= 0) return false;

    // For visualization: percentile normalization is applied in process_frame_depth.
    out_info.depth_dev = (const float*)depth_dev_void;
    out_info.width = W;
    out_info.height = H;
    return true;
}

bool DepthProbeHandler::process_frame_depth(
    NvBufSurface* surface,
    NvDsFrameMeta* frame_meta,
    const DepthTensorInfo& depth_info,
    bool debug)
{
    const int b = (int)frame_meta->batch_id;
    if (b < 0 || b >= (int)surface->batchSize) return false;

    NvBufSurfaceParams& sl = surface->surfaceList[b];

    if (!is_nv12_color_format(sl.colorFormat)) {
        if (debug) {
            std::cout << "[DEPTH] surface not NV12 (fmt=" << (int)sl.colorFormat << ")\n";
        }
        return false;
    }

    uint8_t* base = (uint8_t*)sl.dataPtr;
    int pitchY = (int)sl.pitch;
    int pitchUV = pitchY;
    int outW = (int)sl.width;
    int outH = (int)sl.height;

    uint8_t* y_dev = base;
    uint8_t* uv_dev = base + (size_t)pitchY * (size_t)outH;

    cudaStream_t stream = 0;
    cudaError_t e = depth_to_nv12_colormap_percentile_launch(
        depth_info.depth_dev, depth_info.width, depth_info.height,
        y_dev, uv_dev,
        outW, outH, pitchY, pitchUV,
        stream);

    if (e != cudaSuccess) {
        if (debug) std::cerr << "[DEPTH] CUDA launch error: " << cudaGetErrorString(e) << "\n";
        return false;
    }

    cudaError_t e2 = cudaStreamSynchronize(stream);
    if (e2 != cudaSuccess) {
        if (debug) std::cerr << "[DEPTH] CUDA sync error: " << cudaGetErrorString(e2) << "\n";
        return false;
    }

    if (debug) {
        std::cout << "[DEPTH] frame=" << frame_meta->frame_num
                  << " depth " << depth_info.width << "x" << depth_info.height
                  << " -> NV12 " << outW << "x" << outH << "\n";
    }

    return true;
}

GstPadProbeReturn DepthProbeHandler::handle_buffer(
    GstPad* pad,
    GstPadProbeInfo* info)
{
    (void)pad;

    call_idx++;
    const bool debug = should_debug();

    if (!ensure_buffer_writable(info)) return GST_PAD_PROBE_OK;

    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buf) return GST_PAD_PROBE_OK;

    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buf);
    if (!batch_meta) return GST_PAD_PROBE_OK;

    GstMapInfo in_map{};
    NvBufSurface* surface = map_buffer(buf, in_map);
    if (!surface) return GST_PAD_PROBE_DROP;

    if (!validate_surface(surface, debug)) {
        gst_buffer_unmap(buf, &in_map);
        return GST_PAD_PROBE_DROP;
    }

    surface = copy_and_replace_buffer_surface(buf, in_map, surface);
    if (!surface) {
        if (debug) std::cerr << "[DEPTH] Failed to copy surface\n";
        return GST_PAD_PROBE_DROP;
    }

    int updated = 0;
    for (NvDsMetaList* l_frame = batch_meta->frame_meta_list;
         l_frame;
         l_frame = l_frame->next)
    {
        NvDsFrameMeta* fmeta = (NvDsFrameMeta*)l_frame->data;
        if (!fmeta) continue;

        DepthTensorInfo depth_info;
        if (!extract_depth_tensor(fmeta, depth_info, debug)) continue;

        if (process_frame_depth(surface, fmeta, depth_info, debug)) updated++;
    }

    if (debug && updated == 0) {
        std::cout << "[DEPTH] no frames updated\n";
    }

    gst_buffer_unmap(buf, &in_map);
    return GST_PAD_PROBE_OK;
}

GstPadProbeReturn depth_src_pad_probe_wrapper(
    GstPad* pad,
    GstPadProbeInfo* info,
    gpointer user_data)
{
    auto* handler = reinterpret_cast<DepthProbeHandler*>(user_data);
    return handler->handle_buffer(pad, info);
}
