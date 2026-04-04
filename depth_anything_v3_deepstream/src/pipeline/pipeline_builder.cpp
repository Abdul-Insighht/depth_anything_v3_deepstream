#include "pipeline_builder.h"
#include <iostream>
#include <sstream>

std::string PipelineBuilder::build_source_branch() {
    std::stringstream ss;

    switch (config.pipeline.source_type) {
        case SourceType::CAMERA:
            ss << "v4l2src device=" << config.pipeline.source_uri << " ! "
               << "videoconvert ! "
               << "videorate ! "
               << "video/x-raw,format=RGBA,framerate=" << config.pipeline.framerate << "/1 ! "
               << "nvvideoconvert ! "
               << "video/x-raw(memory:NVMM),format=NV12 ! "
               << "queue ! mux.sink_0 ";
            break;

        case SourceType::FILE:
            ss << "nvurisrcbin uri=file://" << config.pipeline.source_uri
               << " disable-audio=true"
               << " ! mux.sink_0 ";
            break;

        case SourceType::IMAGE: {
            std::string uri = config.pipeline.source_uri;
            std::string ext;
            auto dot = uri.rfind('.');
            if (dot != std::string::npos) {
                ext = uri.substr(dot + 1);
                for (auto& c : ext) c = std::tolower(c);
            }
            std::string decoder;
            if      (ext == "jpg" || ext == "jpeg") decoder = "jpegdec";
            else if (ext == "png")                  decoder = "pngdec";
            else {
                std::cerr << "[ERROR] Unsupported image format '." << ext
                          << "'. Supported: jpg, jpeg, png\n";
                break;
            }
            ss << "filesrc location=" << uri << " ! "
               << decoder << " ! "
               << "imagefreeze ! "
               << "videoconvert ! "
               << "video/x-raw,format=RGBA,framerate=1/1 ! "
               << "nvvideoconvert ! "
               << "video/x-raw(memory:NVMM),format=NV12 ! "
               << "queue ! mux.sink_0 ";
            break;
        }

        case SourceType::RTSP:
            ss << "nvurisrcbin uri=" << config.pipeline.source_uri
               << " latency=200"
               << " rtsp-reconnect-interval=30"
               << " rtsp-reconnect-attempts=-1"
               << " disable-audio=true"
               << " ! queue ! "
               << "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! "
               << "queue ! mux.sink_0 ";
            break;

        case SourceType::URI:
            ss << "nvurisrcbin uri=" << config.pipeline.source_uri
               << " disable-audio=true "
               << "! queue ! "
               << "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! "
               << "queue ! mux.sink_0 ";
            break;
    }

    return ss.str();
}

std::string PipelineBuilder::build_muxer_config() {
    std::stringstream ss;
    ss << "nvstreammux name=mux "
       << "batch-size=" << config.pipeline.batch_size << " "
       << "width=" << config.pipeline.width << " "
       << "height=" << config.pipeline.height << " "
       << "live-source=" << config.pipeline.live_source << " "
       << "batched-push-timeout=" << config.pipeline.batched_push_timeout << " ! ";
    if (config.pipeline.show_original)
        ss << "tee name=t0 ";
    return ss.str();
}

std::string PipelineBuilder::build_inference_and_sink() {
    std::stringstream ss;
    const std::string sync = config.pipeline.live_source ? "false" : "true";

    if (!config.pipeline.show_original) {
        ss << "nvinfer name=depth_anything config-file-path=" << config.infer.config_path << " ! "
           << "nvvideoconvert name=depth_convert ! "
           << "video/x-raw(memory:NVMM),format=NV12 ! "
           << "nveglglessink sync=" << sync;
    } else {
        // Tiled display: original (left) + depth (right)
        // compositor combines RGBA system-memory frames side by side,
        // then nvvideoconvert brings the result back to NVMM for display.
        // The NVMM→CPU→NVMM round-trip is acceptable for demo/recording mode.
        const int W = config.pipeline.width;
        const int H = config.pipeline.height;
        ss << "compositor name=comp "
           << "sink_0::xpos=0 sink_0::ypos=0 sink_0::width=" << W << " sink_0::height=" << H << " "
           << "sink_1::xpos=" << W << " sink_1::ypos=0 sink_1::width=" << W << " sink_1::height=" << H << " ! "
           << "video/x-raw,format=RGBA,width=" << (W * 2) << ",height=" << H << " ! "
           << "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! "
           << "nveglglessink sync=" << sync << " "
           // Original branch → left tile (NVMM→system RGBA)
           << "t0. ! queue ! nvvideoconvert ! video/x-raw,format=RGBA ! comp.sink_0 "
           // Depth branch → right tile
           << "t0. ! nvinfer name=depth_anything config-file-path=" << config.infer.config_path << " ! "
           << "nvvideoconvert name=depth_convert ! video/x-raw(memory:NVMM),format=NV12 ! "
           << "nvvideoconvert ! video/x-raw,format=RGBA ! comp.sink_1";
    }
    return ss.str();
}

std::string PipelineBuilder::build_pipeline_description() {
    std::stringstream ss;
    ss << build_source_branch()
       << build_muxer_config()
       << build_inference_and_sink();
    return ss.str();
}

GstElement* PipelineBuilder::create_pipeline(GError** error) {
    std::string pipeline_desc = build_pipeline_description();
    return gst_parse_launch(pipeline_desc.c_str(), error);
}

bool PipelineProbeAttacher::attach_probe_to_element(
    GstElement* pipeline,
    const char* element_name,
    GstPadProbeCallback callback,
    gpointer user_data,
    GDestroyNotify destroy_notify,
    bool attach_to_src)
{
    GstElement* element = gst_bin_get_by_name(GST_BIN(pipeline), element_name);
    if (!element) {
        std::cerr << "Could not find element named '" << element_name << "'\n";
        return false;
    }

    const char* pad_name = attach_to_src ? "src" : "sink";
    GstPad* pad = gst_element_get_static_pad(element, pad_name);
    if (!pad) {
        std::cerr << "Could not get " << pad_name << " pad of '" << element_name << "'\n";
        gst_object_unref(element);
        return false;
    }

    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, callback, user_data, destroy_notify);
    gst_object_unref(pad);
    gst_object_unref(element);

    return true;
}
