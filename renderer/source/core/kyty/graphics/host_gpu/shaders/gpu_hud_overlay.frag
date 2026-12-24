#version 460
#extension GL_EXT_buffer_reference : require

// Copies a panel the CPU drew (one RGBA8 word per pixel, straight alpha) onto the output, pixel for pixel.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Pixels { uint data[]; };

layout(push_constant) uniform Panel {
	Pixels pixels;
	ivec2  origin;
	ivec2  size;
	uint   hdr;
	uint   solid; // not 0: this colour everywhere, no pixels
} panel;

layout(location = 0) out vec4 color;

vec3 LinearToPq(vec3 normalized) {
	vec3 powered = pow(clamp(normalized, 0.0, 1.0), vec3(2610.0 / 16384.0));
	return pow((3424.0 / 4096.0 + (2413.0 / 128.0) * powered) /
	               (1.0 + (2392.0 / 128.0) * powered), vec3(2523.0 / 32.0));
}

vec3 SdrToHdr10(vec3 rgb) {
	rgb = clamp(rgb, 0.0, 1.0);
	vec3 linear = mix(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3(2.4)),
	                  greaterThan(rgb, vec3(0.04045)));
	const mat3 to_rec2020 = (250.0 / 10000.0) *
	    mat3(0.627404, 0.069097, 0.016391,
	         0.329283, 0.919540, 0.088013,
	         0.043313, 0.011362, 0.895595);
	return LinearToPq(to_rec2020 * linear);
}

void main() {
	// Helper invocations of edge quads lie outside the panel and read too: unclamped, they left the buffer and the
	// device was lost (MMU fault, 18.12.2026; only with odd panel coordinates, i.e. in a small window).
	ivec2 at = clamp(ivec2(gl_FragCoord.xy) - panel.origin, ivec2(0), panel.size - 1);
	vec4  c  = unpackUnorm4x8(panel.solid != 0u ? panel.solid : panel.pixels.data[at.y * panel.size.x + at.x]);
	if (panel.hdr != 0u) c.rgb = SdrToHdr10(c.rgb);
	color = c;
}
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
