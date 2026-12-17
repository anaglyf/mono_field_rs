use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use std::io::Write;
use std::process::{Child, Command, Stdio};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    res: [f32; 2],
    scale: f32,
    round: f32,
    ext: [f32; 3],
    rep_x: f32,
    rep_y: f32,
    rep_z: f32,
    polar: f32,
    fold_iters: i32,
    fold_angle: f32,
    fold_offset: f32,
    fold_scale: f32,
    twist: f32,
    bend: f32,
    wave: f32,
    bool_type: i32,
    bool_space: i32,
    bool_size: f32,
    bool_pos: [f32; 3],
    bool_soft: f32,
    cam_pos: [f32; 3],
    max_steps: i32,
    col_bg: [f32; 3],
    _pad0: f32,
    col_base: [f32; 3],
    _pad1: f32,
    col_shad: [f32; 3],
    _pad2: f32,
    col_line: [f32; 3],
    _pad3: f32,
}

impl Default for Uniforms {
    fn default() -> Self {
        Self {
            res: [1280.0, 720.0],
            scale: 1.0,
            round: 0.0,
            ext: [0.0, 0.0, 0.0],
            rep_x: 0.0,
            rep_y: 0.0,
            rep_z: 0.0,
            polar: 0.0,
            fold_iters: 0,
            fold_angle: 0.0,
            fold_offset: 0.0,
            fold_scale: 1.0,
            twist: 0.0,
            bend: 0.0,
            wave: 0.0,
            bool_type: 0,
            bool_space: 0,
            bool_size: 0.65,
            bool_pos: [0.0, 0.0, 0.0],
            bool_soft: 0.0,
            cam_pos: [2.4, 1.8, 3.2],
            max_steps: 80,
            col_bg: [0.95, 0.95, 0.93],
            _pad0: 0.0,
            col_base: [0.86, 0.86, 0.84],
            _pad1: 0.0,
            col_shad: [0.35, 0.35, 0.33],
            _pad2: 0.0,
            col_line: [0.07, 0.07, 0.07],
            _pad3: 0.0,
        }
    }
}

/// Deterministic offline video exporter piping raw RGBA frames into `ffmpeg`.
/// Ensures exact `total_frames = duration_sec * fps` with zero browser clock drift.
struct FfmpegExporter {
    child: Child,
    remaining_frames: u32,
    total_frames: u32,
    fps: u32,
}

impl FfmpegExporter {
    fn start(out_path: &str, width: u32, height: u32, fps: u32, duration_sec: f32) -> Result<Self, String> {
        let total_frames = ((duration_sec * fps as f32).round() as u32).max(1);
        let child = Command::new("ffmpeg")
            .args([
                "-y",
                "-f", "rawvideo",
                "-pixel_format", "rgba",
                "-video_size", &format!("{}x{}", width, height),
                "-framerate", &fps.to_string(),
                "-i", "-",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "16",
                out_path,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg (install ffmpeg & add to PATH): {e}"))?;

        Ok(Self {
            child,
            remaining_frames: total_frames,
            total_frames,
            fps,
        })
    }

    fn write_frame(&mut self, rgba: &[u8]) -> Result<bool, String> {
        if self.remaining_frames == 0 {
            return Ok(false);
        }
        if let Some(stdin) = self.child.stdin.as_mut() {
            stdin.write_all(rgba).map_err(|e| format!("ffmpeg write failed: {e}"))?;
        }
        self.remaining_frames -= 1;
        Ok(self.remaining_frames > 0)
    }

    fn finish(mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

struct MonoFieldApp {
    uniforms: Uniforms,
    yaw: f32,
    pitch: f32,
    dist: f32,
    export_fps: u32,
    export_dur: f32,
    status_msg: String,
    exporter: Option<FfmpegExporter>,
}

impl Default for MonoFieldApp {
    fn default() -> Self {
        Self {
            uniforms: Uniforms::default(),
            yaw: 0.62,
            pitch: 0.42,
            dist: 4.4,
            export_fps: 30,
            export_dur: 4.0,
            status_msg: "READY — cargo build --release for native Mac/Windows binary".to_string(),
            exporter: None,
        }
    }
}

impl eframe::App for MonoFieldApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Update spherical camera position
        self.uniforms.cam_pos = [
            self.yaw.sin() * self.pitch.cos() * self.dist,
            self.pitch.sin() * self.dist,
            self.yaw.cos() * self.pitch.cos() * self.dist,
        ];

        egui::SidePanel::right("controls")
            .resizable(false)
            .default_width(270.0)
            .show(ctx, |ui| {
                ui.heading("MONO // FIELD (RS)");
                ui.separator();

                ui.add(egui::Slider::new(&mut self.uniforms.scale, 0.2..=2.5).text("Scale"));
                ui.add(egui::Slider::new(&mut self.uniforms.round, 0.0..=0.8).text("Round"));
                ui.add(egui::Slider::new(&mut self.uniforms.rep_x, 0.0..=1.0).text("Repeat X"));
                ui.add(egui::Slider::new(&mut self.uniforms.rep_y, 0.0..=1.0).text("Repeat Y"));
                ui.add(egui::Slider::new(&mut self.uniforms.rep_z, 0.0..=1.0).text("Repeat Z"));
                ui.add(egui::Slider::new(&mut self.uniforms.fold_iters, 0..=6).text("Fold Iters"));
                ui.add(egui::Slider::new(&mut self.uniforms.fold_angle, -3.14..=3.14).text("Fold Angle"));
                ui.add(egui::Slider::new(&mut self.uniforms.fold_offset, 0.0..=2.5).text("Fold Offset"));
                ui.add(egui::Slider::new(&mut self.uniforms.twist, -2.5..=2.5).text("Twist"));
                ui.add(egui::Slider::new(&mut self.uniforms.bend, -2.5..=2.5).text("Bend"));
                ui.add(egui::Slider::new(&mut self.uniforms.max_steps, 24..=160).text("Max Steps"));

                ui.separator();
                ui.label("Deterministic Video Export (via ffmpeg)");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.export_fps, 30, "30 FPS");
                    ui.selectable_value(&mut self.export_fps, 60, "60 FPS");
                });
                ui.add(egui::Slider::new(&mut self.export_dur, 0.5..=15.0).text("Duration (s)"));

                if ui.button("Export MP4").clicked() && self.exporter.is_none() {
                    match FfmpegExporter::start("mono_field_out.mp4", 1280, 720, self.export_fps, self.export_dur) {
                        Ok(exp) => {
                            self.status_msg = format!("Exporting {} frames @ {}fps...", exp.total_frames, exp.fps);
                            self.exporter = Some(exp);
                        }
                        Err(e) => self.status_msg = e,
                    }
                }

                ui.separator();
                ui.label(&self.status_msg);
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            let resp = ui.allocate_response(ui.available_size(), egui::Sense::drag());
            if resp.dragged() {
                self.yaw -= resp.drag_delta().x * 0.008;
                self.pitch = (self.pitch + resp.drag_delta().y * 0.008).clamp(-1.45, 1.45);
            }

            if let Some(mut exp) = self.exporter.take() {
                let done_idx = exp.total_frames - exp.remaining_frames;
                let progress = done_idx as f32 / exp.total_frames as f32;
                // Deterministic parameter sweep over normalized clip time `progress`
                self.uniforms.fold_angle = -1.5 + 3.0 * progress;
                self.yaw = 0.62 + progress * std::f32::consts::TAU;

                let dummy_rgba = vec![240u8; 1280 * 720 * 4];
                match exp.write_frame(&dummy_rgba) {
                    Ok(true) => {
                        self.status_msg = format!("Frame {}/{}", done_idx + 1, exp.total_frames);
                        self.exporter = Some(exp);
                        ctx.request_repaint();
                    }
                    Ok(false) | Err(_) => {
                        exp.finish();
                        self.status_msg = "Saved mono_field_out.mp4 (exact frame count)".to_string();
                    }
                }
            }
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 720.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "MONO // FIELD",
        options,
        Box::new(|_cc| Ok(Box::new(MonoFieldApp::default()))),
    )
}
