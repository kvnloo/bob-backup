use crate::text::Fail;
use super::{prepare_frame, render_image, write_frame, Interp, Opts, Scene};
use std::mem;
use std::sync::mpsc::sync_channel;
use std::thread;

// Return the last stats and the first frame left for Bob's serial loop.
pub(super) fn run(
    it: &mut Interp,
    src: &str,
    o: &Opts,
    n: usize,
    fps: usize,
    written: &mut Vec<String>,
) -> Result<(String, usize), Fail> {
    if o.renders.is_empty() || n == 1 || !o.metal || it.scene.render.shutter.0 > 0.0 {
        return Ok((String::new(), 0));
    }

    // The interpreter holds Rc values, so it stays on this thread. Two rendezvous channels
    // hand over only the current scene and the finished image.
    let mut resume = n;
    let mut last = Scene::new();
    let stats = thread::scope(|scope| -> Result<_, Fail> {
        let (send_scene, scenes) = sync_channel(0);
        let (send_image, images) = sync_channel(0);
        let mut held = it.held;
        let last = &mut last;
        let renderer = scope.spawn(move || -> Result<_, Fail> {
            for scene in scenes {
                *last = scene?;
                let image = render_image(last, o, &mut Vec::new(), 0, true, &mut held)?;
                if send_image.send(image).is_err() {
                    break;
                }
            }
            Ok(held)
        });
        let writer = scope.spawn(move || -> Result<String, Fail> {
            let mut stats = String::new();
            for (k, image) in images.into_iter().enumerate() {
                stats = write_frame(image, o, k, n, fps, written)?;
            }
            Ok(stats)
        });
        for k in 0..n {
            let ready = prepare_frame(it, src, o, crate::math::rl(k as f64), n, fps, true);
            // A script can enable motion blur mid-clip. Drain earlier frames before sampling it.
            if ready.is_ok() && it.scene.render.shutter.0 > 0.0 && it.scene.render.spp >= 4 {
                resume = k;
                break;
            }
            let scene = ready.map(|_| mem::replace(&mut it.scene, Scene::new()));
            let failed = scene.is_err();
            if send_scene.send(scene).is_err() || failed {
                break;
            }
        }
        drop(send_scene);
        // Report a write error from an earlier frame before evaluation or render errors
        // from later ones.
        let stats = writer.join().expect("frame writer panicked")?;
        it.held = renderer.join().expect("frame renderer panicked")?;
        Ok(stats)
    })?;
    if resume == n {
        it.scene = last;
    }
    Ok((stats, resume))
}
