/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef CUCIM_HAS_NVIMGCODEC

#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include <nvimgcodec.h>
#include <cuda_runtime.h>

#include <cucim/io/device.h>
#include <cucim/loader/batch_data_processor.h>
#include <cucim/loader/tile_info.h>

#include "cuslide/nvimgcodec/nvimgcodec_tiff_parser.h"
#include "cuslide/nvimgcodec/nvimgcodec_decoder.h"

namespace cuslide2::loader
{

/**
 * @brief ROI decode request for batch processing
 */
struct RoiDecodeRequest
{
    uint64_t location_index;  // Index in the location array
    uint32_t ifd_index;       // IFD (resolution level) index
    int64_t x;                // ROI start x; may be negative
    int64_t y;                // ROI start y; may be negative
    uint32_t width;           // ROI width
    uint32_t height;          // ROI height
};

/**
 * @brief Batch data processor using nvImageCodec for ROI decoding
 *
 * This processor uses nvImageCodec's batch decoding API to decode multiple
 * ROI regions from a TIFF file in a single decoder.decode() call, writing
 * decoded pixels directly into the ThreadBatchDataLoader's raster ring buffer
 * (zero-copy path via the OutputBufferProvider callback).
 *
 * Key features:
 * - Uses get_sub_code_stream() with ROI for each region
 * - Batches multiple ROI decodes into a single decode call
 * - Zero-copy: decodes directly into the loader's pre-allocated raster slots
 * - Integrates with ThreadBatchDataLoader for multi-threaded loading
 */
class NvImageCodecProcessor : public cucim::loader::BatchDataProcessor
{
public:
    /**
     * @brief Construct a new NvImageCodecProcessor
     *
     * @param tiff_parser Reference to the TIFF parser (provides main_code_stream and IFD info)
     * @param request_location Pointer to location array [x0,y0,x1,y1,...]
     * @param request_size Pointer to size array [w, h]
     * @param location_len Number of locations to decode
     * @param batch_size Batch size for output
     * @param ifd_index IFD index (resolution level) to decode from
     * @param out_device Output device (CPU or CUDA)
     * @param background_value Byte value for pixels outside the image
     */
    NvImageCodecProcessor(cuslide2::nvimgcodec::TiffFileParser& tiff_parser,
                          const int64_t* request_location,
                          const int64_t* request_size,
                          uint64_t location_len,
                          uint32_t batch_size,
                          uint32_t ifd_index,
                          const cucim::io::Device& out_device,
                          uint8_t background_value);

    ~NvImageCodecProcessor() override;

    /**
     * @brief Request decoding of the next batch of ROIs
     */
    uint32_t request(std::deque<uint32_t>& batch_item_counts, uint32_t num_remaining_patches) override;

    /**
     * @brief Wait for a batch to complete decoding
     */
    uint32_t wait_batch(uint32_t index_in_task,
                        std::deque<uint32_t>& batch_item_counts,
                        uint32_t num_remaining_patches) override;

    /**
     * @brief Wait for processing of a specific ROI.
     *
     * With the zero-copy path, decoded data is written directly into the raster
     * buffer, so this method always returns nullptr.  It is retained for
     * interface compatibility.
     */
    std::shared_ptr<cucim::cache::ImageCacheValue> wait_for_processing(uint32_t index) override;

    /**
     * @brief Set the callback that maps location_index → raster buffer address.
     *
     * Called by ThreadBatchDataLoader after construction so that schedule_roi_batch()
     * can pass the output addresses directly to nvImageCodec (zero-copy decode).
     */
    void set_output_buffer_provider(OutputBufferProvider provider) override;

    /**
     * @brief Shutdown the processor
     */
    void shutdown() override;

    /**
     * @brief Get preferred prefetch factor for the loader
     */
    uint32_t preferred_loader_prefetch_factor() const;

private:
    /**
     * @brief Schedule a batch of ROIs for decoding using nvImageCodec batch API
     * @return BatchDecodeState that must be passed to wait_batch_decode()
     */
    cuslide2::nvimgcodec::BatchDecodeState schedule_roi_batch(const std::vector<RoiDecodeRequest>& requests);

    std::atomic<bool> stopped_{false};
    // Single batch prefetch: I/O is typically faster than decode work,
    // so one prefetch batch is sufficient to keep the decoder busy.
    uint32_t preferred_loader_prefetch_factor_ = 1;

    // TIFF parser and IFD info
    cuslide2::nvimgcodec::TiffFileParser& tiff_parser_;
    uint32_t ifd_index_ = 0;
    uint32_t roi_width_ = 0;
    uint32_t roi_height_ = 0;
    size_t roi_size_bytes_ = 0;
    uint32_t image_width_ = 0;
    uint32_t image_height_ = 0;
    size_t pixel_bytes_ = 0;
    uint8_t background_value_ = 0;

    // Device configuration
    cucim::io::Device out_device_;
    bool use_device_memory_ = false;

    // Custom CUDA stream for async decode (avoids blocking the default stream)
    cudaStream_t decode_stream_ = nullptr;

    // Batch configuration
    uint32_t cuda_batch_size_ = 1;

    // nvImageCodec thread safety (nvImageCodec is not thread-safe)
    std::mutex nvimgcodec_mutex_;

    // Output buffer provider (set by ThreadBatchDataLoader after construction)
    OutputBufferProvider output_buffer_provider_;

    // Location info
    const int64_t* request_location_ = nullptr;
    uint64_t location_len_ = 0;

    // Decode batch tracking
    uint64_t next_decode_index_ = 0;

    // The loader submits the next output batch after consuming the previous
    // one. An output batch can contain multiple nvImageCodec decode calls.
    // Regions that are not entirely inside the image are listed in
    // outside_fills; those with no overlap are not decoded at all.
    struct PendingBatch
    {
        std::vector<cuslide2::nvimgcodec::BatchDecodeState> chunks;
        std::vector<RoiDecodeRequest> outside_fills;
        uint32_t item_count = 0;
        std::exception_ptr submission_error;
    };
    PendingBatch pending_batch_;
};

} // namespace cuslide2::loader

#endif // CUCIM_HAS_NVIMGCODEC
