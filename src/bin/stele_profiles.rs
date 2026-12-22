//! Export and derive Stele edit profiles.
//!
//! Usage:
//! - `stele_profiles dump` prints every registered profile as JSON (design choices, derived
//!   bounds, the quantities that enter the knowledge-error ledger, and every Module-SIS instance
//!   with its radius); `scripts/artifact/recompute_constants.py` consumes it.
//! - `stele_profiles derive <W> <H> <edit> [zk] [K=V ...]` derives the profile for one public
//!   statement (edit `crop`, `redact`, `crop_redact`, `gray`, `blur`, `resize`, `downscale2x`,
//!   `tone`; keys `x0 y0 cw ch rw rh bx by out_w out_h`, and for `tone` the curve
//!   `curve=brightness:K|contrast:N/D|levels:LO/HI|gamma:N/D` (default `brightness:32`) on the
//!   window `x0 y0 cw ch` (default: full frame)) and prints its JSON plus derivation timings.
//!   Further edits: `crop_rotate` (keys `x0 y0 cw ch rot`, default the full frame rotated by 90),
//!   `downscale` (`factor=4|8`), `crop_gray`, `crop_blur`, `crop_resize` (`out_w out_h`), and
//!   `crop_downscale` (`factor=2|4|8`) on the crop window `x0 y0 cw ch`. The JSON ends with a
//!   `ledger` object: `r_0`, the fold arities, `M_ck`, `log2 K-hat`, the per-query error
//!   `eps_max = max(r_0, 2 max_l r_l, 10) / |C_acc|`, the checkpoint error `eps_ck`, and (ZK) the
//!   zero-abort chain `B_0..B_6` with its storage limits.
//! - `stele_profiles ledger [bench|real|all]` derives the benchmark statements of the additional
//!   edits (12 MP and 30 MP, non-ZK and ZK; `bench`), the real-capture geometries (`real`), or
//!   both plus every registered profile (`all`, the default) and prints one Markdown row each.
//! - `stele_profiles vk [names...]` builds the reusable verifier key of each registered profile
//!   (all when no name is given) and prints its size and build time.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use stele::compress::{ZkEditRootLayout, VerifierKey};
use stele::edit::EditDesc;
use stele::profile::{
    estimate_msis_core_svp, msis_modulus_log2, registered_edit_profile, EditKind, EditProfile,
    ProfileId, REGISTERED_EDIT_PROFILE_IDS,
};
use stele::profile_builder;
use stele::ring::D;
use stele::tone::ToneCurve;

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn ceil_log2(x: usize) -> usize {
    x.max(1).next_power_of_two().trailing_zeros() as usize
}

/// Reference statement of a registered profile (the benchmark geometry of its tier).
fn reference_desc(p: &EditProfile) -> EditDesc {
    let (w, h) = match p.camera.params.m {
        8192 => (6000, 5000),
        4096 => (4000, 3000),
        _ => (2048, 1536),
    };
    let (crop, boxr, crop_box) = match (w, h) {
        (6000, 5000) => ((1488, 1248, 3008, 2512), (2048, 1712, 1904, 1584), (560, 464, 1904, 1584)),
        (4000, 3000) => ((992, 752, 2000, 1504), (1360, 1024, 1264, 944), (368, 272, 1264, 944)),
        _ => ((512, 384, 1024, 768), (704, 528, 640, 480), (192, 144, 640, 480)),
    };
    match p.edit_kind {
        EditKind::Crop => EditDesc::Crop {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: crop.0,
            y0: crop.1,
            cw: crop.2,
            ch: crop.3,
        },
        EditKind::Redact => EditDesc::redact_mid_grey(w, h, 3, boxr.0, boxr.1, boxr.2, boxr.3),
        EditKind::CropRedact => EditDesc::crop_redact_mid_grey(
            w, h, 3, crop.0, crop.1, crop.2, crop.3, crop_box.0, crop_box.1, crop_box.2, crop_box.3,
        ),
        EditKind::Grayscale => EditDesc::Grayscale { w_in: w, h_in: h },
        EditKind::BoxBlur => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
        EditKind::Downscale2x => EditDesc::Downscale2x { w_in: w, h_in: h, channels: 3 },
        EditKind::Resize => {
            let (wo, ho) = if w == 2048 { (1024, 768) } else { (1920, 1080) };
            EditDesc::Resize { w_in: w, h_in: h, channels: 3, w_out: wo, h_out: ho }
        }
        EditKind::CropRotate => EditDesc::CropRotate {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: crop.0,
            y0: crop.1,
            cw: crop.2,
            ch: crop.3,
            rot: 90,
        },
        EditKind::Downscale => EditDesc::Downscale { w_in: w, h_in: h, channels: 3, factor: 4 },
        EditKind::CropGrayscale => EditDesc::CropGrayscale {
            w_in: w,
            h_in: h,
            x0: crop.0,
            y0: crop.1,
            cw: crop.2,
            ch: crop.3,
        },
        EditKind::CropBoxBlur => EditDesc::CropBoxBlur {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: crop.0,
            y0: crop.1,
            cw: crop.2,
            ch: crop.3,
        },
        EditKind::CropResize => {
            let (wo, ho) = if w == 2048 { (1024, 768) } else { (1920, 1080) };
            EditDesc::CropResize {
                w_in: w,
                h_in: h,
                channels: 3,
                x0: crop.0,
                y0: crop.1,
                cw: crop.2,
                ch: crop.3,
                w_out: wo,
                h_out: ho,
            }
        }
        EditKind::CropDownscale => EditDesc::CropDownscale {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: crop.0,
            y0: crop.1,
            cw: crop.2,
            ch: crop.3,
            factor: 2,
        },
        EditKind::Tone => EditDesc::Tone {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: w,
            ch: h,
            curve: ToneCurve::Brightness { k: 32 },
        },
    }
}

fn kind_name(k: EditKind) -> &'static str {
    match k {
        EditKind::Crop => "crop",
        EditKind::Grayscale => "gray",
        EditKind::BoxBlur => "blur",
        EditKind::Resize => "resize",
        EditKind::Redact => "redact",
        EditKind::CropRedact => "crop_redact",
        EditKind::Downscale2x => "downscale2x",
        EditKind::CropRotate => "crop_rotate",
        EditKind::Downscale => "downscale",
        EditKind::CropGrayscale => "crop_gray",
        EditKind::CropBoxBlur => "crop_blur",
        EditKind::CropResize => "crop_resize",
        EditKind::CropDownscale => "crop_downscale",
        EditKind::Tone => "tone",
    }
}

fn profile_json(p: &EditProfile, desc: &EditDesc) -> String {
    let pv = &p.camera.params;
    let mut o = String::new();
    let ell_v = 6 + pv.m.trailing_zeros() as usize + ceil_log2(pv.r);
    let out_len = desc.output_len().unwrap_or(0);
    let base_ell_w = ceil_log2(out_len);
    let (ell_w_ref, ell_w_max) = match p.rem_layout() {
        Some(rl) => {
            let min_rem = 6 + rl.m_rem.trailing_zeros() as usize + ceil_log2(rl.r_plane);
            (base_ell_w.max(min_rem), min_rem)
        }
        None => (base_ell_w, ell_v),
    };
    let _ = write!(
        o,
        "{{\"name\":\"{}\",\"id\":{},\"kind\":\"{}\",\"zk\":{},\"edit_digest\":\"{}\",\"camera_digest\":\"{}\",",
        p.id.name(),
        p.id as u8,
        kind_name(p.edit_kind),
        p.is_zk(),
        hex(&p.edit_digest),
        hex(&p.camera.camera_digest)
    );
    let _ = write!(
        o,
        "\"camera\":{{\"id\":{},\"m\":{},\"r\":{},\"kappa\":{},\"kappa2\":{},\"m_cam_blind\":{}}},",
        p.camera.id as u8,
        pv.m,
        pv.r,
        pv.kappa,
        pv.kappa2,
        p.camera.blind_cols()
    );
    match (&p.params_rem, p.rem_layout(), p.root_cfg.rem) {
        (Some(pr), Some(rl), Some(rc)) => {
            let _ = write!(
                o,
                "\"rem\":{{\"m_rem\":{},\"r_plane\":{},\"l_planes\":{},\"r_rem\":{},\"kappa_rem\":{},\"kappa_brem\":{},\"kappa_drem\":{},\"split_base\":{}}},",
                rl.m_rem, rl.r_plane, rl.l_planes, pr.r, pr.kappa, pr.kappa2, rc.kappa_drem, rc.split_base
            );
        }
        _ => o.push_str("\"rem\":null,"),
    }
    let (n_0, ell_norm_0) = if p.is_zk() {
        let lay = ZkEditRootLayout::from_config(
            pv,
            p.params_rem.as_ref(),
            p.r_plane,
            p.l_planes,
            &p.root_cfg,
        )
        .expect("ZK root layout");
        (lay.num_vars, p.root_cfg.zk_cfg.as_ref().map_or(0, |z| z.ell_norm_0))
    } else {
        (
            stele::compress::edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                p.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            ),
            0,
        )
    };
    let _ = write!(
        o,
        "\"root\":{{\"n_0\":{},\"beta_0\":{},\"split_base_v\":{},\"kappa_dw\":{},\"kappa_alg\":{},\"ell_norm_0\":{}}},",
        n_0,
        p.root_cfg.beta_0,
        p.root_cfg.split_base_v,
        p.root_cfg.kappa_dw,
        p.root_cfg.zk_cfg.as_ref().map_or(0, |z| z.kappa_alg),
        ell_norm_0
    );
    o.push_str("\"levels\":[");
    let mut n_cur = n_0;
    let mut ell_norms = vec![ell_norm_0];
    for (i, l) in p.schedule.levels.iter().enumerate() {
        let next_norm = if p.is_zk() {
            let lay = l.zk_layout(n_cur).expect("ZK fold layout");
            n_cur = lay.num_vars;
            lay.next_norm_num_vars
        } else {
            n_cur = l.next_witness_len(n_cur);
            None
        };
        if let Some(e) = next_norm {
            ell_norms.push(e);
        }
        let _ = write!(
            o,
            "{}{{\"r\":{},\"kappa_a\":{},\"kappa_b\":{},\"kappa_d\":{},\"split_base\":{},\"digit_log_base\":{},\"digits\":{},\"beta_out\":{},\"n_out\":{}}}",
            if i > 0 { "," } else { "" },
            l.r,
            l.kappa_a,
            l.kappa_b,
            l.kappa_d,
            l.split_base.unwrap_or(0),
            l.digit_log_base,
            l.digits,
            l.beta_out,
            n_cur
        );
    }
    o.push_str("],");
    if p.is_zk() {
        let zt = p.schedule.zk_terminal.as_ref().expect("ZK terminal");
        let lay = zt.checked_layout(n_cur).expect("ZK terminal layout");
        ell_norms.push(lay.ell_norm_6);
        let _ = write!(
            o,
            "\"terminal\":{{\"r_term\":{},\"kappa_term\":{},\"kappa_mu\":{},\"m_term\":{}}},",
            zt.r_term, zt.kappa_term, zt.kappa_mu, lay.m_term
        );
    } else {
        let t = &p.schedule.terminal;
        let _ = write!(
            o,
            "\"terminal\":{{\"r_term\":{},\"kappa_term\":{},\"beta_term_2\":{},\"beta_term_inf\":{},\"m_term\":{}}},",
            t.r_term,
            t.kappa_term,
            t.beta_term_2,
            t.beta_term_inf,
            t.chunk_width(n_cur)
        );
    }
    let _ = write!(
        o,
        "\"ell_norms\":{:?},\"ell_v\":{},\"ell_w_ref\":{},\"ell_w_max\":{},\"ref_desc\":\"{:?}\",\"proof_bytes_ref\":{},",
        ell_norms,
        ell_v,
        ell_w_ref,
        ell_w_max,
        desc,
        p.expected_proof_size(desc).map_or(0, |s| s.total_bytes)
    );
    o.push_str("\"msis\":[");
    let logq = msis_modulus_log2();
    for (i, inst) in p.msis_instances().iter().enumerate() {
        let b = estimate_msis_core_svp(inst.rank, D, logq, inst.l2_radius.log2(), None)
            .map_or(0, |e| e.b);
        let _ = write!(
            o,
            "{}{{\"name\":\"{}\",\"rank\":{},\"width\":{},\"l2_radius\":{:.0},\"b_rust\":{}}}",
            if i > 0 { "," } else { "" },
            inst.name,
            inst.rank,
            inst.width,
            inst.l2_radius,
            b
        );
    }
    o.push_str("]}");
    o
}

/// Knowledge-error ledger of one profile (the formulas of the Fiat-Shamir soundness theorem).
struct Ledger {
    r_v: usize,
    r_rem: usize,
    r0: usize,
    arities: Vec<usize>,
    m_ck: usize,
    log2_k_hat: f64,
    eps_max_num: usize,
    log2_eps_max: f64,
    log2_eps_ck: f64,
    chain: Option<profile_builder::ZeroAbortChain>,
}

/// `log2 |C_acc|` lower bound from the certified acceptance probability.
fn log2_cacc() -> f64 {
    64.0 * 5f64.log2() + stele::challenge::CERTIFIED_P_ACC_LOWER_BOUND.log2()
}

fn ledger(p: &EditProfile) -> Ledger {
    let pv = &p.camera.params;
    let r_v = pv.r;
    let r_rem = p.params_rem.as_ref().map_or(0, |pr| pr.r);
    let r0 = r_v + r_rem;
    let arities: Vec<usize> = p.schedule.levels.iter().map(|l| l.r).collect();
    let zk = p.is_zk();
    let rt = p.schedule.terminal.r_term;
    let (m_ck, log2_k_hat) = if zk {
        let m = r0 + arities.iter().map(|r| 2 * r).sum::<usize>() + 7;
        let k = 8.0
            + 14f64.log2()
            + ((1 + r0) as f64).log2()
            + arities.iter().map(|&r| ((1 + 2 * r) as f64).log2()).sum::<f64>();
        (m, k)
    } else {
        let m = r0 + arities.iter().map(|r| 2 * r).sum::<usize>() + 2 * rt;
        let k = 7.0
            + ((1 + r0) as f64).log2()
            + ((1 + 2 * rt) as f64).log2()
            + arities.iter().map(|&r| ((1 + 2 * r) as f64).log2()).sum::<f64>();
        (m, k)
    };
    // Root PIOP and norm-check numerators.
    let ell_v = 6 + pv.m.trailing_zeros() as usize + ceil_log2(pv.r);
    let ell_w_max = match p.rem_layout() {
        Some(rl) => 6 + rl.m_rem.trailing_zeros() as usize + ceil_log2(rl.r_plane),
        None => ell_v,
    };
    let l_planes = p.rem_layout().map_or(0, |rl| rl.l_planes);
    let root_num = (5 * ell_w_max + 2 * ell_v + 2 * l_planes) as f64 + if zk { 3.0 } else { -1.0 };
    let q = stele::field::P as f64;
    let q4 = q.powi(4);
    let cacc = 2f64.powf(log2_cacc());
    let extraction = m_ck as f64 / cacc;
    let eps_ck = if zk {
        let n_0 = ZkEditRootLayout::from_config(
            pv,
            p.params_rem.as_ref(),
            p.r_plane,
            p.l_planes,
            &p.root_cfg,
        )
        .expect("ZK root layout")
        .num_vars;
        let mut ell_sum = p.root_cfg.zk_cfg.as_ref().map_or(0, |z| z.ell_norm_0);
        let mut n_cur = n_0;
        for l in &p.schedule.levels {
            let lay = l.zk_layout(n_cur).expect("ZK fold layout");
            n_cur = lay.num_vars;
            ell_sum += lay.next_norm_num_vars.unwrap_or(0);
        }
        let zt = p.schedule.zk_terminal.as_ref().expect("ZK terminal");
        ell_sum += zt.checked_layout(n_cur).expect("ZK terminal layout").ell_norm_6;
        let norm_num = (42 + 3 * ell_sum) as f64;
        root_num / (q4 - 1.0)
            + norm_num / (q4 - 1.0)
            + 7.0 * 2f64.powf(-155.574)
            + 7.0 * q.powi(-3)
            + 7.0 * q.powi(-4)
            + extraction
    } else {
        root_num / q4 + 6.0 * 2f64.powf(-239.99) + 6.0 * q.powi(-3) + 6.0 * q.powi(-4) + extraction
    };
    let eps_max_num = r0.max(2 * arities.iter().copied().max().unwrap_or(0)).max(10);
    Ledger {
        r_v,
        r_rem,
        r0,
        arities,
        m_ck,
        log2_k_hat,
        eps_max_num,
        log2_eps_max: (eps_max_num as f64).log2() - log2_cacc(),
        log2_eps_ck: eps_ck.log2(),
        chain: profile_builder::zero_abort_chain(p),
    }
}

fn ledger_json(p: &EditProfile) -> String {
    let l = ledger(p);
    let chain = match &l.chain {
        Some(c) => format!(
            "{{\"z_v1\":{},\"z_rem1\":{},\"root_other\":{},\"B\":{:?},\"limit\":{:?},\"holds\":{}}}",
            c.z_v1,
            c.z_rem1.map_or("null".to_string(), |v| v.to_string()),
            c.root_other,
            c.b,
            c.limit,
            c.holds()
        ),
        None => "null".to_string(),
    };
    format!(
        "{{\"r_v\":{},\"r_rem\":{},\"r0\":{},\"arities\":{:?},\"M_ck\":{},\"log2_K_hat\":{:.4},\"eps_max_num\":{},\"log2_eps_max\":{:.4},\"log2_eps_ck\":{:.4},\"zero_abort\":{}}}",
        l.r_v, l.r_rem, l.r0, l.arities, l.m_ck, l.log2_k_hat, l.eps_max_num, l.log2_eps_max,
        l.log2_eps_ck, chain
    )
}

fn ledger_row(label: &str, w: usize, h: usize, p: &EditProfile) -> String {
    let l = ledger(p);
    let chain = l.chain.as_ref().map_or("-".to_string(), |c| {
        let b: Vec<String> = c.b.iter().map(|v| v.to_string()).collect();
        format!("{} ({})", b.join(","), if c.holds() { "ok" } else { "OVERFLOW" })
    });
    let ar: Vec<String> = l.arities.iter().map(|v| v.to_string()).collect();
    format!(
        "| {label} | {w}x{h} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {} | -{:.3} | -{:.3} | {} | {} |",
        if p.is_zk() { "ZK" } else { "non-ZK" },
        p.camera.params.m,
        l.r_v,
        l.r_rem,
        l.r0,
        ar.join(","),
        l.m_ck,
        l.log2_k_hat,
        l.eps_max_num,
        -l.log2_eps_max,
        -l.log2_eps_ck,
        chain,
        &hex(&p.edit_digest)[..16],
    )
}

/// Benchmark statements of the additional edits at a reference geometry.
fn additional_edit_descs(w: usize, h: usize) -> Vec<(String, EditDesc)> {
    let (x0, y0, cw, ch) = match (w, h) {
        (4000, 3000) => (992, 752, 2000, 1504),
        (6000, 5000) => (1488, 1248, 3008, 2512),
        _ => ((w - w / 2) / 2, (h - h / 2) / 2, w / 2, h / 2),
    };
    let mut v: Vec<(String, EditDesc)> = Vec::new();
    for rot in [90u16, 180, 270] {
        v.push((
            format!("rotate{rot}"),
            EditDesc::CropRotate { w_in: w, h_in: h, channels: 3, x0: 0, y0: 0, cw: w, ch: h, rot },
        ));
    }
    v.push((
        "crop_rotate90".into(),
        EditDesc::CropRotate { w_in: w, h_in: h, channels: 3, x0, y0, cw, ch, rot: 90 },
    ));
    for factor in [4usize, 8] {
        v.push((format!("down{factor}"), EditDesc::Downscale { w_in: w, h_in: h, channels: 3, factor }));
    }
    v.push(("crop_gray".into(), EditDesc::CropGrayscale { w_in: w, h_in: h, x0, y0, cw, ch }));
    v.push(("crop_blur".into(), EditDesc::CropBoxBlur { w_in: w, h_in: h, channels: 3, x0, y0, cw, ch }));
    v.push((
        "crop_resize".into(),
        EditDesc::CropResize {
            w_in: w,
            h_in: h,
            channels: 3,
            x0,
            y0,
            cw,
            ch,
            w_out: 1920,
            h_out: 1080,
        },
    ));
    for factor in [2usize, 4, 8] {
        v.push((
            format!("crop_down{factor}"),
            EditDesc::CropDownscale {
                w_in: w,
                h_in: h,
                channels: 3,
                x0,
                y0,
                cw: cw / factor * factor,
                ch: ch / factor * factor,
                factor,
            },
        ));
    }
    for c in ["brightness:32", "contrast:3/2", "gamma:1/2", "levels:16/235"] {
        let curve = ToneCurve::parse(c).expect("tone curve");
        v.push((
            format!("tone {c}"),
            EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0: 0, y0: 0, cw: w, ch: h, curve },
        ));
    }
    let curve = ToneCurve::parse("contrast:3/2").expect("tone curve");
    v.push((
        "crop tone contrast:3/2".into(),
        EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0, y0, cw, ch, curve },
    ));
    v
}

/// Real-capture statements: crop, redaction, grayscale, and box blur on each capture geometry.
fn real_capture_descs(w: usize, h: usize) -> Vec<(String, EditDesc)> {
    let (cw, ch) = (w / 2, h / 2);
    vec![
        (
            "crop".into(),
            EditDesc::Crop { w_in: w, h_in: h, channels: 3, x0: w / 4, y0: h / 4, cw, ch },
        ),
        ("redact".into(), EditDesc::redact_mid_grey(w, h, 3, w / 4, h / 4, cw, ch)),
        ("gray".into(), EditDesc::Grayscale { w_in: w, h_in: h }),
        ("blur".into(), EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 }),
    ]
}

const LEDGER_HEADER: &str = "| edit | geometry | mode | m_v | r_v | r_rem | r_0 | arities | M_ck | log2 K-hat | eps_max num | log2 eps_max | log2 eps_ck | zero-abort B_0..B_6 | edit digest |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|";

fn parse_desc(args: &[String]) -> (EditDesc, bool) {
    let w: usize = args[0].parse().expect("W");
    let h: usize = args[1].parse().expect("H");
    let edit = args[2].as_str();
    let mut zk = false;
    let mut kv: HashMap<String, usize> = HashMap::new();
    let mut curve = ToneCurve::Brightness { k: 32 };
    for a in &args[3..] {
        if a == "zk" {
            zk = true;
        } else if let Some(c) = a.strip_prefix("curve=") {
            curve = ToneCurve::parse(c).expect("tone curve");
        } else if let Some((k, v)) = a.split_once('=') {
            kv.insert(k.to_string(), v.parse().expect("integer value"));
        }
    }
    let g = |k: &str, d: usize| kv.get(k).copied().unwrap_or(d);
    let desc = match edit {
        "crop" => EditDesc::Crop {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", w / 4),
            y0: g("y0", h / 4),
            cw: g("cw", w / 2),
            ch: g("ch", h / 2),
        },
        "redact" => EditDesc::redact_mid_grey(
            w,
            h,
            3,
            g("x0", w / 4),
            g("y0", h / 4),
            g("rw", w / 2),
            g("rh", h / 2),
        ),
        "crop_redact" => EditDesc::crop_redact_mid_grey(
            w,
            h,
            3,
            g("x0", w / 4),
            g("y0", h / 4),
            g("cw", w / 2),
            g("ch", h / 2),
            g("bx", w / 8),
            g("by", h / 8),
            g("rw", w / 4),
            g("rh", h / 4),
        ),
        "gray" => EditDesc::Grayscale { w_in: w, h_in: h },
        "blur" => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
        "downscale2x" => EditDesc::Downscale2x { w_in: w, h_in: h, channels: 3 },
        "resize" => EditDesc::Resize {
            w_in: w,
            h_in: h,
            channels: 3,
            w_out: g("out_w", 1920),
            h_out: g("out_h", 1080),
        },
        "crop_rotate" => EditDesc::CropRotate {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", 0),
            y0: g("y0", 0),
            cw: g("cw", w),
            ch: g("ch", h),
            rot: g("rot", 90) as u16,
        },
        "downscale" => EditDesc::Downscale { w_in: w, h_in: h, channels: 3, factor: g("factor", 4) },
        "crop_gray" => EditDesc::CropGrayscale {
            w_in: w,
            h_in: h,
            x0: g("x0", w / 4),
            y0: g("y0", h / 4),
            cw: g("cw", w / 2),
            ch: g("ch", h / 2),
        },
        "crop_blur" => EditDesc::CropBoxBlur {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", w / 4),
            y0: g("y0", h / 4),
            cw: g("cw", w / 2),
            ch: g("ch", h / 2),
        },
        "crop_resize" => EditDesc::CropResize {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", w / 4),
            y0: g("y0", h / 4),
            cw: g("cw", w / 2),
            ch: g("ch", h / 2),
            w_out: g("out_w", 1920),
            h_out: g("out_h", 1080),
        },
        "crop_downscale" => EditDesc::CropDownscale {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", w / 4),
            y0: g("y0", h / 4),
            cw: g("cw", w / 2),
            ch: g("ch", h / 2),
            factor: g("factor", 2),
        },
        "tone" => EditDesc::Tone {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", 0),
            y0: g("y0", 0),
            cw: g("cw", w),
            ch: g("ch", h),
            curve,
        },
        other => panic!("unknown edit {other}"),
    };
    (desc, zk)
}

fn main() {
    // `STELE_PROFILES_ARGS` supplies the arguments when the binary runs under a harness that
    // cannot pass command-line arguments.
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        if let Ok(s) = std::env::var("STELE_PROFILES_ARGS") {
            args = s.split_whitespace().map(str::to_string).collect();
        }
    }
    match args.first().map(String::as_str) {
        Some("dump") | None => {
            let rows: Vec<String> = REGISTERED_EDIT_PROFILE_IDS
                .iter()
                .map(|&id| {
                    let p = registered_edit_profile(id).unwrap();
                    profile_json(&p, &reference_desc(&p))
                })
                .collect();
            println!("[\n{}\n]", rows.join(",\n"));
        }
        Some("derive") => {
            assert!(args.len() >= 4, "usage: stele_profiles derive <W> <H> <edit> [zk] [K=V ...]");
            let (desc, zk) = parse_desc(&args[1..]);
            let t0 = Instant::now();
            let p = profile_builder::edit_profile_for_geometry(&desc, zk).unwrap_or_else(|| {
                let (w, h, c) = desc.input_dims();
                let why = profile_builder::camera_profile_for_geometry(w, h, c, zk)
                    .ok_or_else(|| "no camera profile for this geometry".to_string())
                    .and_then(|cam| {
                        profile_builder::derive_design_explained(
                            &cam,
                            EditKind::from_desc(&desc),
                            profile_builder::rem_layout_for_desc(&desc).flatten(),
                        )
                        .map(|_| ())
                    });
                panic!("no profile admits {desc:?}: {why:?}")
            });
            let derive_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let again = profile_builder::edit_profile_for_geometry(&desc, zk).unwrap();
            let cached_s = t1.elapsed().as_secs_f64();
            assert!(again == p && p.validate(&desc));
            let t2 = Instant::now();
            let vk = VerifierKey::new(&p);
            let vk_s = t2.elapsed().as_secs_f64();
            eprintln!(
                "DERIVE profile={} camera_id={:?} derive_s={derive_s:.4} cached_s={cached_s:.6} vk_bytes={} vk_build_s={vk_s:.4} gate_failures={}",
                p.id.name(),
                p.camera.id,
                vk.size_bytes(),
                profile_builder::msis_gate_failures(&p).len()
            );
            let full = profile_json(&p, &desc);
            println!("{},\"ledger\":{}}}", &full[..full.len() - 1], ledger_json(&p));
        }
        Some("ledger") => {
            let which = args.get(1).map_or("all", String::as_str);
            println!("{LEDGER_HEADER}");
            let mut rejected = 0usize;
            let mut emit = |label: &str, desc: &EditDesc, zk: bool| {
                let (w, h, _) = desc.input_dims();
                match profile_builder::edit_profile_for_geometry(desc, zk) {
                    Some(p) => println!("{}", ledger_row(label, w, h, &p)),
                    None => {
                        rejected += 1;
                        println!("| {label} | {w}x{h} | {} | no profile |", if zk { "ZK" } else { "non-ZK" });
                    }
                }
            };
            if matches!(which, "bench" | "all") {
                for (w, h) in [(4000usize, 3000usize), (6000, 5000)] {
                    for zk in [false, true] {
                        for (label, desc) in additional_edit_descs(w, h) {
                            emit(&label, &desc, zk);
                        }
                    }
                }
            }
            if matches!(which, "real" | "all") {
                for (w, h) in [(9504usize, 6320usize), (4128, 2752), (4080, 3072), (4032, 3024)] {
                    for zk in [false, true] {
                        for (label, desc) in real_capture_descs(w, h) {
                            emit(&label, &desc, zk);
                        }
                    }
                }
            }
            if which == "all" {
                for &id in REGISTERED_EDIT_PROFILE_IDS {
                    let p = registered_edit_profile(id).unwrap();
                    let (w, h, _) = reference_desc(&p).input_dims();
                    println!("{}", ledger_row(id.name(), w, h, &p));
                }
            }
            eprintln!("LEDGER rejected={rejected}");
        }
        Some("vk") => {
            let names: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            println!("profile,zk,vk_bytes,vk_build_s,profile_build_s");
            for &id in REGISTERED_EDIT_PROFILE_IDS {
                if !names.is_empty() && !names.contains(&id.name()) {
                    continue;
                }
                let t0 = Instant::now();
                let p = registered_edit_profile(id).unwrap();
                let build_s = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let vk = VerifierKey::new(&p);
                let vk_s = t1.elapsed().as_secs_f64();
                println!("{},{},{},{vk_s:.4},{build_s:.6}", id.name(), p.is_zk(), vk.size_bytes());
            }
        }
        Some(other) => {
            let _ = ProfileId::InsecureTestOnly;
            panic!("unknown command {other}; use dump | derive | ledger | vk")
        }
    }
}
