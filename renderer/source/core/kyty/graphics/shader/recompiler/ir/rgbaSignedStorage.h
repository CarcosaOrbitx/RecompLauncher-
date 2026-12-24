#pragma once
#include "graphics/shader/recompiler/ir/ShaderIR.h"
namespace Libs::Graphics::ShaderRecompiler::IR {
[[nodiscard]] constexpr Prospero::BufferFormat StorageFormatForSignedChannels(const ImageResource& image, Prospero::BufferFormat format) {
    if (image.resource_class == ImageResourceClass::Storage && image.written && !image.atomic &&
        format == Prospero::BufferFormat::k16_16_16_16SInt)
        return Prospero::BufferFormat::k16_16_16_16UInt;
    return RawSignedStorageFormat(image, format);
}
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
