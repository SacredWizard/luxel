//! Headless render of every primitive and series type, in four panels:
//! candles + markers + price line | OHLC bars + dashed SMA + step line |
//! area | baseline + histogram. Saved as PPM.
//! `cargo run -p luxel-gpu --example offscreen -- out.ppm`
use luxel_core::{Band, Camera2D, Point, Rect, Rgba, Segment, Shape};
use luxel_finance::{
    AreaStyle, BarStyle, BaselineStyle, CandleStyle, HistogramSeries, HistogramStyle, LineDash,
    LineSeries, LineStyle, Lod, Marker, MarkerPosition, Markers, OhlcSeries, PriceLine, area,
    baseline, candles, histogram, line, markers, ohlc_bars, price_lines, random_walk, sma,
};
use luxel_gpu::{Layer, Renderer, wgpu};

#[derive(Default)]
struct Inst {
    rects: Vec<Rect>,
    segs: Vec<Segment>,
    pts: Vec<Point>,
    bands: Vec<Band>,
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "offscreen.ppm".into());
    let (w, h) = (1400u32, 800u32);
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("device");
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let renderer = Renderer::new(&device, format, 1);

    let series = OhlcSeries::new(random_walk(400, 42));
    let n = 120usize;
    let range = (series.len() - n, series.len());
    let (lo, hi) = series.price_range(range.0, range.1).unwrap();
    let pad = (hi - lo) * 0.12;
    let ctx = Lod {
        floor: lo - pad * 4.0,
        ..Lod::new(0, range, (range.0 as f64, lo))
    };
    let closes = series.closes();
    let sma20 = LineSeries::new(&sma(series.bars(), 20));
    let blue = Rgba::rgb(41, 98, 255);

    // panel 1: candles with borders, markers, a price line
    let mut p1 = Inst::default();
    let cs = CandleStyle {
        border_up: Some(Rgba::rgb(200, 255, 245)),
        border_down: Some(Rgba::rgb(255, 210, 210)),
        ..Default::default()
    };
    candles(&series, &cs, &ctx, &mut p1.rects);
    let i0 = range.0;
    let ms = Markers::new(vec![
        Marker::new(
            i0 + 20,
            MarkerPosition::BelowBar,
            Shape::ArrowUp,
            Rgba::rgb(38, 166, 154),
        )
        .text("buy"),
        Marker::new(
            i0 + 60,
            MarkerPosition::AboveBar,
            Shape::ArrowDown,
            Rgba::rgb(239, 83, 80),
        )
        .text("sell"),
        Marker::new(
            i0 + 60,
            MarkerPosition::AboveBar,
            Shape::Circle,
            Rgba::rgb(255, 193, 7),
        ),
        Marker::new(
            i0 + 90,
            MarkerPosition::InBar,
            Shape::Square,
            Rgba::rgb(171, 71, 188),
        ),
        Marker::new(
            i0 + 100,
            MarkerPosition::BelowBar,
            Shape::Diamond,
            Rgba::rgb(0, 188, 212),
        ),
    ]);
    markers(&series, &ms, &ctx, &mut p1.pts, &mut Vec::new());
    price_lines(
        &[PriceLine::new((lo + hi) * 0.5, Rgba::rgb(255, 152, 0)).title("target")],
        &ctx,
        &mut p1.segs,
    );

    // panel 2: OHLC bars, dashed SMA, step line with point markers
    let mut p2 = Inst::default();
    ohlc_bars(&series, &BarStyle::default(), &ctx, &mut p2.rects);
    line(
        &sma20,
        &LineStyle::new(Rgba::rgb(255, 193, 7)).dash(LineDash::Dashed),
        &ctx,
        true,
        &mut p2.segs,
        &mut p2.pts,
    );
    let stepped = LineSeries::new(
        &series
            .bars()
            .iter()
            .enumerate()
            .map(|(i, b)| if i % 8 == 0 { b.close } else { f64::NAN })
            .collect::<Vec<_>>(),
    );
    let _ = stepped;
    let step_vals: Vec<f64> = series
        .bars()
        .iter()
        .enumerate()
        .map(|(i, _)| lo + pad + ((i / 15) % 4) as f64 * pad)
        .collect();
    line(
        &LineSeries::new(&step_vals),
        &LineStyle::new(Rgba::rgb(171, 71, 188))
            .steps()
            .point_markers(3.0),
        &ctx,
        true,
        &mut p2.segs,
        &mut p2.pts,
    );

    // panel 3: area of closes
    let mut p3 = Inst::default();
    area(
        &closes,
        &AreaStyle::new(blue),
        &ctx,
        false,
        &mut p3.bands,
        &mut p3.segs,
        &mut p3.pts,
    );

    // panel 4: baseline around the mid price + histogram of close-to-close moves
    let mut p4 = Inst::default();
    let mid = (lo + hi) * 0.5;
    let moves: Vec<f64> = series
        .bars()
        .windows(2)
        .map(|b| b[1].close - b[0].close)
        .collect();
    let mut moves = moves;
    moves.insert(0, 0.0);
    let colors = moves
        .iter()
        .map(|m| {
            Some(if *m >= 0.0 {
                Rgba::rgba(38, 166, 154, 160)
            } else {
                Rgba::rgba(239, 83, 80, 160)
            })
        })
        .collect();
    let scale = (hi - lo) * 0.25 / moves.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let hist = HistogramSeries::with_colors(
        &moves
            .iter()
            .map(|m| lo + pad * 0.5 + m * scale)
            .collect::<Vec<_>>(),
        colors,
    );
    histogram(
        &hist,
        &HistogramStyle {
            base: lo + pad * 0.5,
            ..Default::default()
        },
        &ctx,
        &mut p4.rects,
    );
    baseline(
        &closes,
        &BaselineStyle::new(mid),
        &ctx,
        false,
        &mut p4.bands,
        &mut p4.segs,
        &mut p4.pts,
    );

    let panels = [p1, p2, p3, p4];
    let (pw, ph) = (w / 2, h / 2);
    let cam = Camera2D::new(
        (range.0 as f64, range.1 as f64),
        (lo - pad, hi + pad),
        (pw as f64, ph as f64),
    );
    let layers: Vec<Layer> = panels
        .iter()
        .map(|p| {
            let mut l = Layer::new(&device, &renderer);
            l.set_bands(&device, &queue, &p.bands);
            l.set_rects(&device, &queue, &p.rects);
            l.set_segments(&device, &queue, &p.segs);
            l.set_points(&device, &queue, &p.pts);
            l.set_view(
                &queue,
                cam.gpu_transform(ctx.origin),
                [pw as f32, ph as f32],
            );
            l
        })
        .collect();

    let view = tex.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.07,
                        g: 0.08,
                        b: 0.1,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        for (i, layer) in layers.iter().enumerate() {
            let (x, y) = ((i as u32 % 2) * pw, (i as u32 / 2) * ph);
            pass.set_viewport(
                x as f32 + 8.0,
                y as f32 + 8.0,
                pw as f32 - 16.0,
                ph as f32 - 16.0,
                0.0,
                1.0,
            );
            renderer.draw(&mut pass, layer);
        }
    }
    let bpr = (w * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (bpr * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = buf.slice(..).get_mapped_range();
    let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let i = (y * bpr + x * 4) as usize;
            ppm.extend_from_slice(&data[i..i + 3]);
        }
    }
    std::fs::write(&out, ppm).unwrap();
    println!("wrote {out}");
}
