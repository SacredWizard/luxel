//! # luxel-gpu
//!
//! wgpu renderer for `luxel-core` primitives. Works with any wgpu host:
//! egui (`egui-wgpu` paint callback), iced, bevy, winit, or headless.
//!
//! * Data lives in persistent instance buffers ([`Layer`]); pan/zoom only
//!   rewrites a 32-byte uniform, so a static dataset costs zero uploads.
//! * One draw call per primitive kind per layer, regardless of item count.
//! * Only vertex/instance buffers and a uniform are used, so it runs on
//!   WebGPU **and** the WebGL2 fallback.

use bytemuck::{Pod, Zeroable};
use luxel_core::{Band, GpuTransform, Point, Rect, Segment};
use wgpu::util::DeviceExt;

pub use wgpu;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ViewUniform {
    scale: [f32; 2],
    offset: [f32; 2],
    viewport_px: [f32; 2],
    _pad: [f32; 2],
}

/// Shared pipelines. Create once per device + target format.
pub struct Renderer {
    layout: wgpu::BindGroupLayout,
    rect: wgpu::RenderPipeline,
    segment: wgpu::RenderPipeline,
    point: wgpu::RenderPipeline,
    band: wgpu::RenderPipeline,
}

const RECT_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x2, 1 => Float32x2, 2 => Float32x2, 3 => Uint32, 4 => Float32
];
const SEG_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x2, 1 => Float32x2, 2 => Uint32, 3 => Float32, 4 => Float32x2
];
const POINT_ATTRS: [wgpu::VertexAttribute; 5] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Uint32, 2 => Float32, 3 => Uint32, 4 => Float32];
const BAND_ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32, 3 => Uint32, 4 => Uint32, 5 => Uint32];

impl Renderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, sample_count: u32) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("luxel shaders"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "const SRGB_TARGET: bool = {};\n{}",
                    format.is_srgb(),
                    include_str!("shaders.wgsl")
                )
                .into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("luxel view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                // the band fragment shader reads the viewport size
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("luxel"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |vs: &str, fs: &str, stride: usize, attrs: &[wgpu::VertexAttribute]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: stride as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: attrs,
                    }],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            rect: make("vs_rect", "fs_solid", size_of::<Rect>(), &RECT_ATTRS),
            segment: make("vs_segment", "fs_segment", size_of::<Segment>(), &SEG_ATTRS),
            point: make("vs_point", "fs_point", size_of::<Point>(), &POINT_ATTRS),
            band: make("vs_band", "fs_band", size_of::<Band>(), &BAND_ATTRS),
            layout,
        }
    }

    /// Record draw calls for a layer (4 draw calls max), back to front:
    /// fills (bands), rects, segments, points.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, layer: &Layer) {
        pass.set_bind_group(0, &layer.bind_group, &[]);
        for (pipe, buf) in [
            (&self.band, &layer.bands),
            (&self.rect, &layer.rects),
            (&self.segment, &layer.segments),
            (&self.point, &layer.points),
        ] {
            if buf.len > 0 {
                pass.set_pipeline(pipe);
                pass.set_vertex_buffer(0, buf.buffer.slice(..));
                pass.draw(0..6, 0..buf.len);
            }
        }
    }
}

/// A growable GPU instance buffer.
struct InstanceBuf {
    buffer: wgpu::Buffer,
    capacity: u64,
    len: u32,
}

impl InstanceBuf {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("luxel instances"),
                size: 256,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            capacity: 256,
            len: 0,
        }
    }

    fn upload<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let need = bytes.len() as u64;
        if need > self.capacity {
            self.capacity = need.next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("luxel instances"),
                size: self.capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        self.len = data.len() as u32;
    }
}

/// One coordinate space (e.g. the candle pane, the volume pane, a scatter
/// plot) with its own transform and instance buffers.
pub struct Layer {
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    rects: InstanceBuf,
    segments: InstanceBuf,
    points: InstanceBuf,
    bands: InstanceBuf,
}

impl Layer {
    pub fn new(device: &wgpu::Device, renderer: &Renderer) -> Self {
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("luxel view"),
            contents: bytemuck::bytes_of(&ViewUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("luxel view"),
            layout: &renderer.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        Self {
            uniform,
            bind_group,
            rects: InstanceBuf::new(device),
            segments: InstanceBuf::new(device),
            points: InstanceBuf::new(device),
            bands: InstanceBuf::new(device),
        }
    }

    /// Update the view (cheap: 32 bytes). `viewport_px` is the size of the
    /// render-pass viewport in physical pixels.
    pub fn set_view(&self, queue: &wgpu::Queue, t: GpuTransform, viewport_px: [f32; 2]) {
        let u = ViewUniform {
            scale: t.scale,
            offset: t.offset,
            viewport_px,
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    pub fn set_rects(&mut self, d: &wgpu::Device, q: &wgpu::Queue, data: &[Rect]) {
        self.rects.upload(d, q, data);
    }
    pub fn set_segments(&mut self, d: &wgpu::Device, q: &wgpu::Queue, data: &[Segment]) {
        self.segments.upload(d, q, data);
    }
    pub fn set_points(&mut self, d: &wgpu::Device, q: &wgpu::Queue, data: &[Point]) {
        self.points.upload(d, q, data);
    }

    pub fn set_bands(&mut self, d: &wgpu::Device, q: &wgpu::Queue, data: &[Band]) {
        self.bands.upload(d, q, data);
    }

    /// Instance counts (bands, rects, segments, points).
    pub fn counts(&self) -> (u32, u32, u32, u32) {
        (
            self.bands.len,
            self.rects.len,
            self.segments.len,
            self.points.len,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pipeline must pass wgpu validation (shader/layout mismatches
    /// only show up here, not at compile time). Skipped without a GPU.
    #[test]
    fn pipelines_validate_on_a_real_device() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no GPU adapter: skipping pipeline validation");
            return;
        };
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&Default::default()))
        else {
            eprintln!("GPU adapter without default limits: skipping pipeline validation");
            return;
        };
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        ] {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _ = Renderer::new(&device, format, 1);
            let err = pollster::block_on(scope.pop());
            assert!(err.is_none(), "{format:?}: {err:?}");
        }
    }

    /// The vertex attributes must cover each instance struct exactly (up to
    /// explicit padding), or the shader reads garbage.
    fn covered(attrs: &[wgpu::VertexAttribute]) -> u64 {
        attrs
            .iter()
            .map(|a| a.offset + a.format.size())
            .max()
            .unwrap()
    }

    #[test]
    fn vertex_layouts_match_instance_structs() {
        assert_eq!(covered(&RECT_ATTRS), size_of::<Rect>() as u64);
        assert_eq!(covered(&SEG_ATTRS), size_of::<Segment>() as u64);
        assert_eq!(covered(&POINT_ATTRS), size_of::<Point>() as u64);
        assert_eq!(covered(&BAND_ATTRS), size_of::<Band>() as u64);
    }
}
