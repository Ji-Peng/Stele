//! Tests for the deterministic profile builder.

use super::*;
use crate::compress::{
    commit_camera_for_profile_with_seed_and_threads, prove_edit_compressed_with_blinding,
    verify_edit_compressed,
};
use crate::e2e::pack_image;
use crate::mldsa;
use crate::profile::{registered_edit_profile, REGISTERED_EDIT_PROFILE_IDS};
use crate::zk;
use std::time::Instant;

fn descs(w: usize, h: usize) -> Vec<(&'static str, EditDesc)> {
    let (cw, ch) = (w / 2, h / 2);
    vec![
        ("crop", EditDesc::Crop { w_in: w, h_in: h, channels: 3, x0: w / 4, y0: h / 4, cw, ch }),
        ("redact", EditDesc::redact_mid_grey(w, h, 3, w / 3, h / 3, w / 4, h / 4)),
        ("gray", EditDesc::Grayscale { w_in: w, h_in: h }),
        ("blur", EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 }),
        ("down2x", EditDesc::Downscale2x { w_in: w & !1, h_in: h & !1, channels: 3 }),
        (
            "resize",
            EditDesc::Resize { w_in: w, h_in: h, channels: 3, w_out: w * 5 / 8, h_out: h * 5 / 8 },
        ),
    ]
}

fn min_block(p: &EditProfile) -> usize {
    p.msis_instances()
        .iter()
        .map(|i| {
            estimate_msis_core_svp(i.rank, D, msis_modulus_log2(), i.l2_radius.log2(), None)
                .map_or(0, |e| e.b)
        })
        .min()
        .unwrap_or(0)
}

#[test]
fn camera_layout_rule_reproduces_registered_tiers() {
    assert_eq!(camera_layout_for_input(6000 * 5000 * 3), Some((8192, 172)));
    assert_eq!(camera_layout_for_input(4000 * 3000 * 3), Some((4096, 138)));
    assert_eq!(camera_layout_for_input(2048 * 1536 * 3), Some((1024, 144)));
    for (w, h, cam, cam_zk) in [
        (6000, 5000, CameraProfile::hc_30mp(), CameraProfile::hc_cam_30mp_zk()),
        (4000, 3000, CameraProfile::hc_12mp(), CameraProfile::hc_cam_12mp_zk()),
        (2048, 1536, CameraProfile::hc_3mp(), CameraProfile::hc_cam_3mp_zk()),
    ] {
        assert_eq!(camera_profile_for_geometry(w, h, 3, false), Some(cam));
        assert_eq!(camera_profile_for_geometry(w, h, 3, true), Some(cam_zk));
    }
    for bytes in [1usize, 63, 64, 100_000, 921_600, 37_601_280, 180_195_840] {
        let (m, r) = camera_layout_for_input(bytes).unwrap();
        assert!(is_canonical_camera_layout(m, r), "{bytes}: ({m}, {r})");
        assert!(D * m * r >= bytes);
    }
}

/// On the reference geometries the statement-level entry point returns exactly the registered
/// profiles, for any crop or redaction rectangle (the rectangle is part of the public statement,
/// not of the profile), and every registered design rebuilds its registered profile.
#[test]
fn reference_geometries_select_registered_profiles() {
    for &id in REGISTERED_EDIT_PROFILE_IDS {
        let reg = registered_edit_profile(id).unwrap();
        let (w, h) = match reg.camera.params.m {
            8192 => (6000, 5000),
            4096 => (4000, 3000),
            _ => (2048, 1536),
        };
        let desc = match reg.edit_kind {
            EditKind::Crop => {
                EditDesc::Crop { w_in: w, h_in: h, channels: 3, x0: 7, y0: 3, cw: 333, ch: 17 }
            }
            EditKind::Redact => EditDesc::redact_mid_grey(w, h, 3, 1, 2, 77, 55),
            EditKind::CropRedact => {
                EditDesc::crop_redact_mid_grey(w, h, 3, 16, 16, 640, 480, 8, 8, 64, 32)
            }
            EditKind::Grayscale => EditDesc::Grayscale { w_in: w, h_in: h },
            EditKind::BoxBlur => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
            EditKind::Downscale2x => EditDesc::Downscale2x { w_in: w, h_in: h, channels: 3 },
            EditKind::Resize => {
                let (wo, ho) = if w == 2048 { (1024, 768) } else { (1920, 1080) };
                EditDesc::Resize { w_in: w, h_in: h, channels: 3, w_out: wo, h_out: ho }
            }
            EditKind::CropRotate
            | EditKind::Downscale
            | EditKind::CropGrayscale
            | EditKind::CropBoxBlur
            | EditKind::CropResize
            | EditKind::CropDownscale => {
                unreachable!("only the 7 benchmark edit kinds have registered profiles")
            }
            EditKind::Tone => unreachable!("tone curves have no registered profile"),
        };
        let got = edit_profile_for_geometry(&desc, reg.is_zk()).expect("profile");
        assert_eq!(got, reg, "{id:?}");
        let design = registered_design(id).unwrap();
        assert_eq!(build_edit_profile(&design).unwrap(), reg);
    }
}

/// Derived profiles for non-tier geometries pass the Module-SIS gate, are canonical (trusted),
/// and reject tampering. Prints derivation time and expected proof size, and the size of the
/// rule-derived design on each reference geometry next to the frozen profile.
#[test]
fn derived_profiles_pass_gate_and_are_canonical() {
    for (w, h) in [(640usize, 480usize), (4032, 3024), (4080, 3072), (9504, 6320)] {
        for zk in [false, true] {
            for (name, desc) in descs(w, h) {
                let t0 = Instant::now();
                let p = edit_profile_for_geometry(&desc, zk).unwrap_or_else(|| {
                    let cam = camera_profile_for_geometry(w, h, 3, zk);
                    let why = cam.map(|c| {
                        derive_design_explained(
                            &c,
                            EditKind::from_desc(&desc),
                            rem_layout_for_desc(&desc).flatten(),
                        )
                        .err()
                    });
                    panic!("no profile for {name} {w}x{h} zk={zk}: {why:?}")
                });
                let derive_s = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let again = edit_profile_for_geometry(&desc, zk).unwrap();
                let cached_s = t1.elapsed().as_secs_f64();
                assert_eq!(p, again);
                assert!(p.validate(&desc), "{name} {w}x{h} zk={zk}");
                assert!(p.is_registered() && p.camera.is_registered());
                assert!(msis_gate_failures(&p).is_empty());
                let size = p.expected_proof_size(&desc).unwrap().total_bytes;
                let ar: Vec<usize> = p.schedule.levels.iter().map(|l| l.r).collect();
                eprintln!(
                    "DERIVED {name} {w}x{h} zk={zk} id={:?} cam={:?} m={} r={} k=({},{}) rem={:?} sb={} arities={ar:?} min_b={} bytes={size} derive_s={derive_s:.4} cached_s={cached_s:.6}",
                    p.id,
                    p.camera.id,
                    p.camera.params.m,
                    p.camera.params.r,
                    p.camera.params.kappa,
                    p.camera.params.kappa2,
                    p.rem_layout(),
                    p.root_cfg.split_base_v,
                    min_block(&p),
                );
                if matches!(p.id, ProfileId::DerivedEdit | ProfileId::DerivedEditZk) {
                    let mut bad = p.clone();
                    bad.schedule.levels[0].kappa_a += 1;
                    assert!(!bad.is_registered());
                    let mut bad = p.clone();
                    bad.edit_seed[0] ^= 1;
                    assert!(!bad.is_registered());
                }
            }
        }
    }
    // Rule-derived designs on the reference geometries, next to the frozen profiles.
    for (w, h) in [(6000usize, 5000usize), (4000, 3000), (2048, 1536)] {
        for zk in [false, true] {
            for (name, desc) in descs(w, h) {
                let reg = edit_profile_for_geometry(&desc, zk).unwrap();
                let rem = canonical_rem_layout(&reg.camera, &desc).unwrap();
                let d = derive_design(&reg.camera, EditKind::from_desc(&desc), rem).unwrap();
                let p = build_edit_profile(&d).unwrap();
                assert!(msis_gate_failures(&p).is_empty());
                eprintln!(
                    "RULE_VS_FROZEN {name} {w}x{h} zk={zk} frozen_id={:?} frozen_bytes={} rule_bytes={} frozen_rem={:?} rule_rem={:?} frozen_sb={} rule_sb={} rule_sched={:?}",
                    reg.id,
                    reg.expected_proof_size(&desc).unwrap().total_bytes,
                    p.expected_proof_size(&desc).unwrap().total_bytes,
                    reg.rem_layout(),
                    p.rem_layout(),
                    reg.root_cfg.split_base_v,
                    p.root_cfg.split_base_v,
                    d.schedule,
                );
            }
        }
    }
}

/// Re-shaping a seeded schedule equals assembling the schedule from scratch.
#[test]
fn reshaped_schedules_equal_fresh_schedules() {
    for zk in [false, true] {
        for (_, desc) in descs(4080, 3072) {
            let p = edit_profile_for_geometry(&desc, zk).unwrap();
            let cam = p.camera.clone();
            let rem = canonical_rem_layout(&cam, &desc).unwrap();
            let d = derive_design(&cam, EditKind::from_desc(&desc), rem).unwrap();
            let root = build_root(&d).unwrap();
            let template = build_schedule(&d, root.n_0, root.cfg.beta_0).unwrap();
            let n = schedule_arities(&d.schedule).len();
            for trial in 0..20usize {
                let ar: Vec<usize> = (0..n).map(|l| 2 + (trial * 7 + l * 13) % 40).collect();
                let fresh = build_schedule(
                    &ProfileDesign { schedule: with_arities(&d.schedule, &ar), ..d.clone() },
                    root.n_0,
                    root.cfg.beta_0,
                );
                let reshaped =
                    template.with_level_shapes(&shapes(zk, &ar), root.n_0, root.cfg.beta_0);
                assert_eq!(fresh, reshaped, "zk={zk} arities={ar:?}");
            }
        }
    }
}

/// Prove and verify on derived profiles end to end; the verifier re-derives the profile from the
/// signed camera message and the edit description only.
#[test]
fn derived_profiles_prove_and_verify_end_to_end() {
    let (pk, sk) = mldsa::keypair_from_seed(&[0x42u8; mldsa::SEED_BYTES]);
    for zk in [false, true] {
        for (name, desc) in descs(640, 480) {
            let p = edit_profile_for_geometry(&desc, zk).unwrap();
            assert!(matches!(
                p.camera.id,
                CameraProfileId::DerivedCamera | CameraProfileId::DerivedCameraZk
            ));
            let n = desc.input_len().unwrap();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
            let v: Vec<u8> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) as u8
                })
                .collect();
            let f = pack_image(&v, &p.camera.params);
            let blind = zk.then_some([0x5Au8; zk::SECRET_SEED_BYTES]);
            let (u_v, t_v) =
                commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, blind.as_ref(), 4);
            let msg = CameraSignedMsg::from_edit_profile(&p, &desc, u_v.clone());
            let sig = msg.sign_deterministic(&sk);
            let (w, proof) = prove_edit_compressed_with_blinding(
                &p,
                &f,
                &u_v,
                &t_v,
                blind.as_ref(),
                &pk,
                &sig,
                &desc,
            )
            .unwrap_or_else(|e| panic!("prove {name} zk={zk}: {e:?}"));
            assert_eq!(w, desc.apply(&v).0, "{name}: public output must be the canonical edit");
            let bytes = proof.to_bytes(&p);
            assert_eq!(bytes.len(), p.expected_proof_size(&desc).unwrap().total_bytes);
            let vp = edit_profile_for_statement(&msg, &desc).expect("statement profile");
            assert_eq!(vp, p);
            assert!(verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w, &bytes), "{name} zk={zk}");
            let mut w_bad = w.clone();
            w_bad[0] ^= 1;
            assert!(!verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w_bad, &bytes));
            eprintln!("E2E_DERIVED {name} zk={zk} id={:?} bytes={} ok", p.id, bytes.len());
        }
    }
}

/// End-to-end prove+verify (non-ZK and ZK) on derived profiles for every new geometric and
/// composed edit on 64x48 and odd 37x23 images, plus negative tamper/geometry rejection tests.
#[test]
fn new_geom_and_composed_edits_e2e_nonzk_and_zk_accept_and_reject() {
    let (pk, sk) = mldsa::keypair_from_seed(&[0x73u8; mldsa::SEED_BYTES]);

    let cases: Vec<(&'static str, EditDesc)> = vec![
        // 64x48: all new edit families and all three rotations.
        (
            "64x48_rot90_sq",
            EditDesc::CropRotate {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 10,
                y0: 8,
                cw: 24,
                ch: 24,
                rot: 90,
            },
        ),
        (
            "64x48_rot180",
            EditDesc::CropRotate {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 31,
                ch: 25,
                rot: 180,
            },
        ),
        (
            "64x48_rot270",
            EditDesc::CropRotate {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 31,
                ch: 25,
                rot: 270,
            },
        ),
        ("64x48_down4", EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 4 }),
        ("64x48_down8", EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 8 }),
        (
            "64x48_crop_gray",
            EditDesc::CropGrayscale { w_in: 64, h_in: 48, x0: 7, y0: 5, cw: 33, ch: 25 },
        ),
        (
            "64x48_crop_blur",
            EditDesc::CropBoxBlur {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 34,
                ch: 26,
            },
        ),
        (
            "64x48_crop_resize",
            EditDesc::CropResize {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 8,
                y0: 6,
                cw: 40,
                ch: 30,
                w_out: 19,
                h_out: 13,
            },
        ),
        (
            "64x48_crop_down2",
            EditDesc::CropDownscale {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 32,
                ch: 24,
                factor: 2,
            },
        ),
        (
            "64x48_crop_down4",
            EditDesc::CropDownscale {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 32,
                ch: 24,
                factor: 4,
            },
        ),
        (
            "64x48_crop_down8",
            EditDesc::CropDownscale {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 32,
                ch: 24,
                factor: 8,
            },
        ),
        // Odd 37x23: every edit allowed on odd input dimensions.
        (
            "37x23_rot90",
            EditDesc::CropRotate {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 19,
                ch: 13,
                rot: 90,
            },
        ),
        (
            "37x23_crop_gray",
            EditDesc::CropGrayscale { w_in: 37, h_in: 23, x0: 5, y0: 3, cw: 21, ch: 15 },
        ),
        (
            "37x23_crop_blur",
            EditDesc::CropBoxBlur {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 4,
                y0: 3,
                cw: 21,
                ch: 15,
            },
        ),
        (
            "37x23_crop_resize",
            EditDesc::CropResize {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 23,
                ch: 15,
                w_out: 11,
                h_out: 9,
            },
        ),
        (
            "37x23_crop_down4",
            EditDesc::CropDownscale {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 24,
                ch: 16,
                factor: 4,
            },
        ),
        (
            "37x23_crop_down8",
            EditDesc::CropDownscale {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 24,
                ch: 16,
                factor: 8,
            },
        ),
    ];

    for zk in [false, true] {
        for (name, desc) in &cases {
            let p = edit_profile_for_geometry(desc, zk)
                .unwrap_or_else(|| panic!("no derived profile for {name} zk={zk}"));
            assert!(matches!(p.id, ProfileId::DerivedEdit | ProfileId::DerivedEditZk));
            assert!(p.validate(desc) && p.is_registered() && p.camera.is_registered());
            assert!(msis_gate_failures(&p).is_empty(), "MSIS gate failed for {name} zk={zk}");

            let n = desc.input_len().unwrap();
            let mut seed = 0x517C_C1B7_2722_0A95u64 ^ (n as u64) ^ (zk as u64);
            let v: Vec<u8> = (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as u8
                })
                .collect();
            let f = pack_image(&v, &p.camera.params);
            let blind = zk.then_some([0xA5u8; zk::SECRET_SEED_BYTES]);
            let (u_v, t_v) =
                commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, blind.as_ref(), 4);
            let msg = CameraSignedMsg::from_edit_profile(&p, desc, u_v.clone());
            let sig = msg.sign_deterministic(&sk);

            let (w, proof) = prove_edit_compressed_with_blinding(
                &p,
                &f,
                &u_v,
                &t_v,
                blind.as_ref(),
                &pk,
                &sig,
                desc,
            )
            .unwrap_or_else(|e| panic!("prove {name} zk={zk}: {e:?}"));
            assert_eq!(w, desc.apply(&v).0, "{name}: output mismatch");

            let bytes = proof.to_bytes(&p);
            assert_eq!(bytes.len(), p.expected_proof_size(desc).unwrap().total_bytes);

            let vp = edit_profile_for_statement(&msg, desc).expect("statement profile");
            assert_eq!(vp, p);
            assert!(
                verify_edit_compressed(&vp, &msg, &pk, &sig, desc, &w, &bytes),
                "honest verify failed for {name} zk={zk}"
            );

            // Negative 1: wrong output pixel must reject.
            let mut w_bad = w.clone();
            w_bad[0] ^= 1;
            assert!(
                !verify_edit_compressed(&vp, &msg, &pk, &sig, desc, &w_bad, &bytes),
                "tampered w[0] accepted for {name} zk={zk}"
            );

            // Negative 2: wrong rotation angle (both other valid angles and invalid angle 45).
            if let EditDesc::CropRotate { w_in, h_in, channels, x0, y0, cw, ch, rot } = *desc {
                for bad_rot in [90u16, 180, 270, 45] {
                    if bad_rot == rot {
                        continue;
                    }
                    let bad_desc = EditDesc::CropRotate {
                        w_in,
                        h_in,
                        channels,
                        x0,
                        y0,
                        cw,
                        ch,
                        rot: bad_rot,
                    };
                    if bad_rot == 45 {
                        assert!(edit_profile_for_statement(&msg, &bad_desc).is_none());
                    }
                    assert!(
                        !verify_edit_compressed(&vp, &msg, &pk, &sig, &bad_desc, &w, &bytes),
                        "wrong rot={bad_rot} accepted for {name} zk={zk}"
                    );
                }
            }

            // Negative 3: out-of-bounds geometry must be rejected by statement derivation & verifier.
            let oob_desc = match *desc {
                EditDesc::CropRotate { w_in, h_in, channels, y0, cw, ch, rot, .. } => {
                    EditDesc::CropRotate { w_in, h_in, channels, x0: w_in, y0, cw, ch, rot }
                }
                EditDesc::Downscale { w_in, h_in, channels, factor } => {
                    EditDesc::Downscale { w_in: w_in + 1, h_in, channels, factor }
                }
                EditDesc::CropGrayscale { w_in, h_in, y0, cw, ch, .. } => {
                    EditDesc::CropGrayscale { w_in, h_in, x0: w_in, y0, cw, ch }
                }
                EditDesc::CropBoxBlur { w_in, h_in, channels, y0, cw, ch, .. } => {
                    EditDesc::CropBoxBlur { w_in, h_in, channels, x0: w_in, y0, cw, ch }
                }
                EditDesc::CropResize { w_in, h_in, channels, y0, cw, ch, w_out, h_out, .. } => {
                    EditDesc::CropResize {
                        w_in,
                        h_in,
                        channels,
                        x0: w_in,
                        y0,
                        cw,
                        ch,
                        w_out,
                        h_out,
                    }
                }
                EditDesc::CropDownscale { w_in, h_in, channels, y0, cw, ch, factor, .. } => {
                    EditDesc::CropDownscale {
                        w_in,
                        h_in,
                        channels,
                        x0: w_in,
                        y0,
                        cw,
                        ch,
                        factor,
                    }
                }
                _ => unreachable!(),
            };
            assert!(!oob_desc.is_valid());
            assert!(edit_profile_for_statement(&msg, &oob_desc).is_none());
            assert!(
                !verify_edit_compressed(&vp, &msg, &pk, &sig, &oob_desc, &w, &bytes),
                "out-of-bounds descriptor accepted for {name} zk={zk}"
            );

            // Negative 4: tampered in-bounds crop offset (same output dims and profile) must reject.
            let shifted_desc = match *desc {
                EditDesc::CropRotate { w_in, h_in, channels, x0, y0, cw, ch, rot }
                    if x0 + 1 + cw <= w_in =>
                {
                    Some(EditDesc::CropRotate { w_in, h_in, channels, x0: x0 + 1, y0, cw, ch, rot })
                }
                EditDesc::CropGrayscale { w_in, h_in, x0, y0, cw, ch } if x0 + 1 + cw <= w_in => {
                    Some(EditDesc::CropGrayscale { w_in, h_in, x0: x0 + 1, y0, cw, ch })
                }
                EditDesc::CropBoxBlur { w_in, h_in, channels, x0, y0, cw, ch }
                    if x0 + 1 + cw <= w_in =>
                {
                    Some(EditDesc::CropBoxBlur { w_in, h_in, channels, x0: x0 + 1, y0, cw, ch })
                }
                EditDesc::CropResize { w_in, h_in, channels, x0, y0, cw, ch, w_out, h_out }
                    if x0 + 1 + cw <= w_in =>
                {
                    Some(EditDesc::CropResize {
                        w_in,
                        h_in,
                        channels,
                        x0: x0 + 1,
                        y0,
                        cw,
                        ch,
                        w_out,
                        h_out,
                    })
                }
                EditDesc::CropDownscale { w_in, h_in, channels, x0, y0, cw, ch, factor }
                    if x0 + 1 + cw <= w_in =>
                {
                    Some(EditDesc::CropDownscale {
                        w_in,
                        h_in,
                        channels,
                        x0: x0 + 1,
                        y0,
                        cw,
                        ch,
                        factor,
                    })
                }
                _ => None,
            };
            if let Some(s_desc) = shifted_desc {
                assert!(
                    !verify_edit_compressed(&vp, &msg, &pk, &sig, &s_desc, &w, &bytes),
                    "shifted crop offset accepted for {name} zk={zk}"
                );
            }
        }
    }
}

fn tone_curves() -> [crate::tone::ToneCurve; 4] {
    use crate::tone::ToneCurve;
    [
        ToneCurve::Brightness { k: 32 },
        ToneCurve::Contrast { num: 3, den: 2 },
        ToneCurve::Gamma { num: 1, den: 2 },
        ToneCurve::Levels { lo: 16, hi: 235 },
    ]
}

/// Tone statements on a `w x h` RGB capture: every benchmark curve on the full frame and on an
/// unaligned window.
fn tone_descs(w: usize, h: usize) -> Vec<(String, EditDesc)> {
    let mut out = Vec::new();
    for curve in tone_curves() {
        out.push((
            format!("tone-full-{curve}"),
            EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0: 0, y0: 0, cw: w, ch: h, curve },
        ));
        out.push((
            format!("tone-crop-{curve}"),
            EditDesc::Tone {
                w_in: w,
                h_in: h,
                channels: 3,
                x0: w / 4 + 1,
                y0: h / 4 + 3,
                cw: w / 2 - 5,
                ch: h / 2 - 7,
                curve,
            },
        ));
    }
    out
}

/// Deterministic test capture with extreme values at the first and last byte of the window.
fn tone_test_image(desc: &EditDesc) -> Vec<u8> {
    let EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } = *desc else { unreachable!() };
    let n = desc.input_len().unwrap();
    let mut seed = 0x2545_F491_4F6C_DD1Du64 ^ (n as u64);
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        })
        .collect();
    v[(y0 * w_in + x0) * channels] = 255;
    v[((y0 + ch - 1) * w_in + x0 + cw - 1) * channels + channels - 1] = 0;
    v
}

/// Byte-plane entries (each at most 255) with `sum_i weights[i] * planes[i] = value`, filled
/// greedily from the largest weight; `None` for negative or unrepresentable values.
fn forged_plane_entries(value: i64, weights: &[u64]) -> Option<Vec<u8>> {
    if value < 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(weights[i]));
    let mut left = value as u64;
    let mut out = vec![0u8; weights.len()];
    for i in order {
        let p = (left / weights[i]).min(255);
        out[i] = p as u8;
        left -= p * weights[i];
    }
    (left == 0).then_some(out)
}

/// Remainder layouts of tone statements stay within the `r_0` cap and pass the profile gate at
/// the evaluation geometries (full frame and benchmark crop, non-ZK and ZK), including an 8-plane
/// curve at 30 MP.
#[test]
fn tone_profiles_pass_gate_within_r0_cap() {
    use crate::tone::ToneCurve;
    let crop_rect = |w: usize, h: usize| match (w, h) {
        (4000, 3000) => (992, 752, 2000, 1504),
        (6000, 5000) => (1488, 1248, 3008, 2512),
        _ => ((w - w / 2) / 2, (h - h / 2) / 2, w / 2, h / 2),
    };
    let mut cases = Vec::new();
    for (w, h) in [(640usize, 480usize), (4000, 3000), (6000, 5000)] {
        let (cx, cy, cw, ch) = crop_rect(w, h);
        for curve in tone_curves() {
            cases.push(EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0: 0, y0: 0, cw: w, ch: h, curve });
            cases.push(EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0: cx, y0: cy, cw, ch, curve });
        }
    }
    // Brightness +200 maps [55, 255] to 255, so R = 201 and the remainder takes 8 planes.
    let eight = ToneCurve::Brightness { k: 200 };
    assert_eq!(crate::tone::tone_encoding(&eight).unwrap().r, 201);
    assert_eq!(overlap_weights(201).len(), 8);
    cases.push(EditDesc::Tone {
        w_in: 6000,
        h_in: 5000,
        channels: 3,
        x0: 0,
        y0: 0,
        cw: 6000,
        ch: 5000,
        curve: eight,
    });
    for desc in cases {
        for zk in [false, true] {
            let EditDesc::Tone { w_in, h_in, cw, ch, curve, .. } = desc else { unreachable!() };
            let label = format!("{curve} {w_in}x{h_in} window {cw}x{ch} zk={zk}");
            let p = edit_profile_for_geometry(&desc, zk).unwrap_or_else(|| panic!("no profile: {label}"));
            assert_eq!(p.edit_kind, EditKind::Tone);
            assert!(p.validate(&desc), "{label}");
            assert!(p.is_registered() && p.camera.is_registered(), "{label}");
            assert!(msis_gate_failures(&p).is_empty(), "{label}");
            let rl = p.rem_layout().expect("tone statements carry a remainder");
            assert_eq!(rl.l_planes, overlap_weights(desc.divisor()).len());
            let r0 = p.camera.params.r + rl.l_planes * rl.r_plane;
            assert!(r0 <= TONE_R0_CAP, "{label}: r_0 = {r0}");
            // Layouts above the cap: the builder refuses them, a profile assembled from the
            // uncapped design fails validation and registration, and the compressed geometry
            // check (shared by every prover and verifier path) refuses them.
            for big in rem_layout_candidates(&desc)
                .unwrap()
                .into_iter()
                .filter(|c| p.camera.params.r + c.l_planes * c.r_plane > TONE_R0_CAP)
            {
                assert!(
                    derived_edit_profile(&p.camera, EditKind::Tone, Some(big)).is_none(),
                    "{label}: builder accepted {big:?}"
                );
                if let Some(q) = derive_design(&p.camera, EditKind::Tone, Some(big))
                    .and_then(|d| build_edit_profile(&d))
                {
                    assert!(!q.validate(&desc), "{label}: validate accepted {big:?}");
                    assert!(!q.is_registered(), "{label}: registry accepted {big:?}");
                    assert!(
                        crate::compress::validate_compressed_edit_geometry(
                            q.params_v(),
                            q.params_rem.as_ref(),
                            q.r_plane,
                            q.l_planes,
                            &desc,
                        )
                        .is_none(),
                        "{label}: geometry check accepted {big:?}"
                    );
                }
            }
            eprintln!(
                "TONE_PROFILE {label} R={} rem={rl:?} r_v={} r_0={r0} bytes={}",
                desc.divisor(),
                p.camera.params.r,
                p.expected_proof_size(&desc).unwrap().total_bytes
            );
        }
    }
}

/// Tone statements prove and verify on derived 640x480 profiles (non-ZK and ZK, four curves,
/// full frame and window); non-ZK proofs are identical at 1 and 16 threads; and the verifier
/// rejects (a) a neighbouring image value, (b) a value outside the curve's image, (c) another
/// curve, (d) a shifted window, (f) the same geometry presented as a crop.
#[test]
fn tone_derived_profiles_prove_and_verify_end_to_end() {
    use crate::compress::prove_edit_compressed_with_blinding_timings;
    use crate::tone::ToneCurve;
    let (pk, sk) = mldsa::keypair_from_seed(&[0x24u8; mldsa::SEED_BYTES]);
    for zk in [false, true] {
        for (name, desc) in tone_descs(640, 480) {
            let EditDesc::Tone { w_in, h_in, channels, x0, y0, cw, ch, curve } = desc else {
                unreachable!()
            };
            let p = edit_profile_for_geometry(&desc, zk).unwrap();
            let v = tone_test_image(&desc);
            let f = pack_image(&v, &p.camera.params);
            let blind = zk.then_some([0x3Cu8; zk::SECRET_SEED_BYTES]);
            let (u_v, t_v) =
                commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, blind.as_ref(), 4);
            let msg = CameraSignedMsg::from_edit_profile(&p, &desc, u_v.clone());
            let sig = msg.sign_deterministic(&sk);
            let (w, proof) =
                prove_edit_compressed_with_blinding(&p, &f, &u_v, &t_v, blind.as_ref(), &pk, &sig, &desc)
                    .unwrap_or_else(|e| panic!("prove {name} zk={zk}: {e:?}"));
            assert_eq!(w, desc.apply(&v).0, "{name}: public output must be the tone-mapped window");
            let bytes = proof.to_bytes(&p);
            assert_eq!(bytes.len(), p.expected_proof_size(&desc).unwrap().total_bytes);
            let vp = edit_profile_for_statement(&msg, &desc).expect("statement profile");
            assert_eq!(vp, p);
            assert!(verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w, &bytes), "{name} zk={zk}");

            if !zk {
                for th in [1usize, 16] {
                    let (w_t, proof_t, _) = prove_edit_compressed_with_blinding_timings(
                        &p, &f, &u_v, &t_v, None, &pk, &sig, &desc, th,
                    )
                    .unwrap();
                    assert_eq!(w_t, w);
                    assert!(proof_t.to_bytes(&p) == bytes, "{name}: proof differs at {th} threads");
                }
            }

            let enc = desc.tone_enc().unwrap();
            // (a) Neighbouring image value.
            let b0 = w[0] as usize;
            let nb = (b0 + 1..256).find(|&b| enc.in_image[b]).or_else(|| (0..b0).rev().find(|&b| enc.in_image[b]));
            let mut w_bad = w.clone();
            w_bad[0] = nb.unwrap() as u8;
            assert!(!verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w_bad, &bytes), "{name}: (a)");
            // (b) Value outside the image.
            if let Some(out) = (0..256usize).find(|&b| !enc.in_image[b]) {
                let mut w_out = w.clone();
                let last = w_out.len() - 1;
                w_out[last] = out as u8;
                assert!(!verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w_out, &bytes), "{name}: (b)");
            }
            // (c) Other curves on the same window.
            for alt in [ToneCurve::Brightness { k: 33 }, ToneCurve::Contrast { num: 3, den: 2 }] {
                if alt == curve {
                    continue;
                }
                let d_alt = EditDesc::Tone { w_in, h_in, channels, x0, y0, cw, ch, curve: alt };
                assert!(!verify_edit_compressed(&p, &msg, &pk, &sig, &d_alt, &w, &bytes), "{name}: (c) {alt}");
                if let Some(vp_alt) = edit_profile_for_statement(&msg, &d_alt) {
                    assert!(
                        !verify_edit_compressed(&vp_alt, &msg, &pk, &sig, &d_alt, &w, &bytes),
                        "{name}: (c) {alt} under its own profile"
                    );
                }
            }
            // (d) Shifted window.
            if x0 > 0 {
                let d_sh = EditDesc::Tone { w_in, h_in, channels, x0: x0 - 1, y0, cw, ch, curve };
                let vp_sh = edit_profile_for_statement(&msg, &d_sh).unwrap();
                assert!(!verify_edit_compressed(&vp_sh, &msg, &pk, &sig, &d_sh, &w, &bytes), "{name}: (d)");
            }
            // (f) The same geometry presented as a crop.
            let d_crop = EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch };
            assert!(!verify_edit_compressed(&p, &msg, &pk, &sig, &d_crop, &w, &bytes), "{name}: (f)");
            if let Some(vp_c) = edit_profile_for_statement(&msg, &d_crop) {
                assert!(!verify_edit_compressed(&vp_c, &msg, &pk, &sig, &d_crop, &w, &bytes), "{name}: (f')");
            }
            eprintln!("E2E_TONE {name} zk={zk} R={} bytes={} ok", desc.divisor(), bytes.len());
        }
    }
}

/// Forgeries through the remainder planes are rejected (non-ZK and ZK): (e1) honest output with
/// a non-Boolean but value-preserving plane entry; (e2) the output byte replaced by
/// `tau(v - 1) != tau(v)` with the out-of-range remainder `mu v - a` spread over non-Boolean
/// planes; (g) a saturated pixel (`v = 255`, brightness +32) claimed as 254.
#[test]
fn tone_remainder_plane_forgeries_are_rejected() {
    use crate::compress::{
        prove_edit_compressed_from_witness_for_test, prove_edit_compressed_zk_from_witness_for_test,
    };
    use crate::rangeproof::decompose_remainders_compact;
    use crate::tone::ToneCurve;
    let (pk, sk) = mldsa::keypair_from_seed(&[0x25u8; mldsa::SEED_BYTES]);
    let curves = [
        ToneCurve::Brightness { k: 32 },
        ToneCurve::Contrast { num: 3, den: 2 },
        ToneCurve::Gamma { num: 1, den: 2 },
        ToneCurve::Levels { lo: 16, hi: 235 },
    ];
    for zk in [false, true] {
        for (ci, curve) in curves.into_iter().enumerate() {
            if zk && ci >= 2 {
                continue;
            }
            let desc = EditDesc::Tone {
                w_in: 640,
                h_in: 480,
                channels: 3,
                x0: 161,
                y0: 123,
                cw: 315,
                ch: 233,
                curve,
            };
            let EditDesc::Tone { w_in, channels, x0, y0, cw, .. } = desc else { unreachable!() };
            let p = edit_profile_for_geometry(&desc, zk).unwrap();
            let v = tone_test_image(&desc);
            let f = pack_image(&v, &p.camera.params);
            let blind = [0x6Bu8; zk::SECRET_SEED_BYTES];
            let (u_v, t_v) =
                commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, zk.then_some(&blind), 4);
            let msg = CameraSignedMsg::from_edit_profile(&p, &desc, u_v.clone());
            let sig = msg.sign_deterministic(&sk);
            let enc = desc.tone_enc().unwrap();
            let r_div = desc.divisor();
            let weights = overlap_weights(r_div);
            let (w, rem) = desc.apply(&v);
            let row = cw * channels;
            let j_of = |k: usize| ((y0 + k / row) * w_in + x0) * channels + k % row;
            let mut rng_seed = [0u8; zk::SECRET_SEED_BYTES];
            rng_seed[0] = ci as u8;
            let mut rng = zk::Shake256Rng::from_seed(b"tone-forgery-test", &rng_seed);
            let mut prove = |w_f: &[u8], planes: Vec<Vec<u8>>| -> Vec<u8> {
                let pf = if zk {
                    prove_edit_compressed_zk_from_witness_for_test(
                        &p, &f, &u_v, &t_v, &blind, &pk, &sig, &desc, w_f, rem.clone(), Some(planes),
                        &mut rng, 2,
                    )
                } else {
                    prove_edit_compressed_from_witness_for_test(
                        &p, &f, &u_v, &t_v, &pk, &sig, &desc, w_f, rem.clone(), Some(planes), 2,
                    )
                };
                pf.to_bytes(&p)
            };
            let honest_planes = decompose_remainders_compact(&rem, r_div);
            let honest = prove(&w, honest_planes.clone());
            assert!(verify_edit_compressed(&p, &msg, &pk, &sig, &desc, &w, &honest), "{curve} zk={zk}: honest");

            // (e1) Value-preserving non-Boolean plane entry: move one unit of weight 2 to plane 0.
            if weights.len() >= 2 && weights[1] == 2 {
                if let Some(k) = (0..w.len()).find(|&k| honest_planes[1][k] == 1) {
                    let mut planes = honest_planes.clone();
                    planes[1][k] = 0;
                    planes[0][k] += 2;
                    let pf = prove(&w, planes);
                    assert!(!verify_edit_compressed(&p, &msg, &pk, &sig, &desc, &w, &pf), "{curve} zk={zk}: (e1)");
                }
            }

            // (e2) w_k := tau(v - 1) with remainder mu v - a in non-Boolean planes.
            let target = (0..w.len()).find(|&k| {
                let x = v[j_of(k)];
                x > 0 && enc.lut[x as usize - 1] != w[k]
            });
            if let Some(k) = target {
                let x = v[j_of(k)] as i64;
                let b = enc.lut[x as usize - 1];
                let forged_rem = enc.mu[b as usize] as i64 * x - enc.a[b as usize] as i64;
                assert!(forged_rem >= r_div as i64, "{curve}: encoding predicate");
                let entries = forged_plane_entries(forged_rem, &weights).unwrap();
                let mut planes = honest_planes.clone();
                for (pl, &e) in planes.iter_mut().zip(&entries) {
                    pl[k] = e;
                }
                let mut w_f = w.clone();
                w_f[k] = b;
                let pf = prove(&w_f, planes);
                assert!(!verify_edit_compressed(&p, &msg, &pk, &sig, &desc, &w_f, &pf), "{curve} zk={zk}: (e2)");
            }

            // (g) Saturated pixel claimed one step below.
            if curve == (ToneCurve::Brightness { k: 32 }) {
                let k = (0..w.len()).find(|&k| v[j_of(k)] == 255).unwrap();
                assert_eq!(w[k], 255);
                let forged_rem = enc.mu[254] as i64 * 255 - enc.a[254] as i64;
                let entries = forged_plane_entries(forged_rem, &weights).unwrap();
                let mut planes = honest_planes.clone();
                for (pl, &e) in planes.iter_mut().zip(&entries) {
                    pl[k] = e;
                }
                let mut w_f = w.clone();
                w_f[k] = 254;
                let pf = prove(&w_f, planes);
                assert!(!verify_edit_compressed(&p, &msg, &pk, &sig, &desc, &w_f, &pf), "zk={zk}: (g)");
            }
            eprintln!("TONE_FORGERY {curve} zk={zk} R={r_div} rejected");
        }
    }
}

/// Pinned proof digests for the geometric and composed edits (rotation, 4x/8x downscale and the
/// crop compositions) at small geometries, non-ZK and ZK, under fixed seeds. Every case is
/// proven at 1 and 4 threads (identical bytes) and verified.
#[test]
fn new_edits_proof_digests_golden() {
    use crate::compress::{
        prove_edit_compressed_with_blinding_rng_and_timings, verify_edit_compressed_with_timings,
    };
    use crate::xof::Shake256;

    let rot = |w_in, h_in, x0, y0, cw, ch, rot| EditDesc::CropRotate {
        w_in,
        h_in,
        channels: 3,
        x0,
        y0,
        cw,
        ch,
        rot,
    };
    let cdown = |w_in, h_in, x0, y0, cw, ch, factor| EditDesc::CropDownscale {
        w_in,
        h_in,
        channels: 3,
        x0,
        y0,
        cw,
        ch,
        factor,
    };
    let cases: Vec<(&'static str, EditDesc, [&'static str; 2])> = vec![
        ("rot90_64x48", rot(64, 48, 10, 8, 24, 24, 90), [
                "3f72354b00f5da800af5ac2a6c1d670bb8b5c3a80ae69b739205d41e858f816a",
                "daeb1755628a25c57a210e300cbf3cdc116375c56def9527bfdc37d1be1451df",
            ]),
        ("rot180_64x48", rot(64, 48, 7, 5, 31, 25, 180), [
                "e35e4d160e06bbb1be0ce5ebb9dba49d5b4e422df30e5cea4c87edcf3b95f373",
                "8cdb41dada8e260f4fe6df58a813e64e78891fc77410f36a42d8634fb9a0d89d",
            ]),
        ("rot270_64x48", rot(64, 48, 7, 5, 31, 25, 270), [
                "4bf5f8171137441253caa50da230ca34768c53ef523b5ac3ba024c1447bb7d56",
                "d2635ce190a7dbaa9745434bfa2d04579b33827f7d0faa52d48c9822cca0dec6",
            ]),
        ("rot90_37x23", rot(37, 23, 5, 3, 19, 13, 90), [
                "3e590fb9ac1a36c06800c3693ff884c0192ac50ab51e147b8a6f18a4be099853",
                "3c4a51b2855c3bc2b7d29f5adbd976db95064b35e16399639f67d3513cbcfedd",
            ]),
        ("rot90_full_160x120", rot(160, 120, 0, 0, 160, 120, 90), [
                "c49089f5b5ee537681d565fcb6d5fe6d1a92be37d1234ebaaa36472d66aec1e6",
                "a8b56ba565f698f5e71c703797e7173fa1bd1416f4680eff25e1ef4bdc4834c2",
            ]),
        ("rot180_full_160x120", rot(160, 120, 0, 0, 160, 120, 180), [
                "55e7db8c9118908c79b5e56a80ca10ac9bc56e2c8a0b779da28404c807b77da0",
                "ed864c09c34170769c9a8f8d0ca6b3ea98f06f5c672c85f1898256aa749861d8",
            ]),
        ("rot270_full_160x120", rot(160, 120, 0, 0, 160, 120, 270), [
                "a69f1912eda6afb82dae30cad5971bdd4dc15a0ee89aec5f54d040e2eb349e39",
                "5763145f0c8002ab6150fcb9e94021437af4a0fd2cc1e0f863b761f6e9766239",
            ]),
        ("rot90_crop_160x120", rot(160, 120, 21, 13, 97, 71, 90), [
                "2e5b14ce43e25e425b85f4916356429fbbe1a0281286a9935089a2d497391799",
                "44a8e6e0ac515cfd419a54b4d5a719ced286304905aef224e11ffaac447af84f",
            ]),
        (
            "down4_64x48",
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 4 },
            [
                "4d67a5e0428a67f74c1d6994ad949d438c1926c46ca3364664702558ed0c7b9e",
                "d16717a6bd5d46300288152081f797def242cebb490008b848b044d424387162",
            ],
        ),
        (
            "down8_64x48",
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 8 },
            [
                "09e8f94fe2156180cd93d89d14489934c8cea344c7c529ddc9e8beafe2b16364",
                "6b29b6edee40e2f6f88152c279a17f954450ee2bde8b705d8ddbda115738fdb8",
            ],
        ),
        (
            "down4_36x28",
            EditDesc::Downscale { w_in: 36, h_in: 28, channels: 3, factor: 4 },
            [
                "89232d244f5c92872badda892075f8a481dba509789e5c0de1780c21e81415dc",
                "12cd0fa0da0a63200de8e54da6797d4481fb2f12776bb9c5e2a42a29e45dc404",
            ],
        ),
        (
            "down4_160x120",
            EditDesc::Downscale { w_in: 160, h_in: 120, channels: 3, factor: 4 },
            [
                "260dc221eb1e497232e2961b53862c9e92f01074c50f9aaa4fc1b8f0cf695ec2",
                "839a0cb71fffe34200780d547008e7599bbfa5532378536d8509567de3f956e4",
            ],
        ),
        (
            "down8_160x120",
            EditDesc::Downscale { w_in: 160, h_in: 120, channels: 3, factor: 8 },
            [
                "e85fd93b3bd6672fc8e26bd7b5e733f67ca5eb6fc198263cf8adb79f6881796b",
                "4c8f751c1e176c0de1741ba1fecd5e822a0dcbf4fdd63b08c1ce5c751edc0b87",
            ],
        ),
        (
            "crop_gray_64x48",
            EditDesc::CropGrayscale { w_in: 64, h_in: 48, x0: 7, y0: 5, cw: 33, ch: 25 },
            [
                "86d7de1b574899a7ed8285a961da26bf0da93b0df5d5c92e323b36c0ca9ada53",
                "8d4a378cf2e63ec38872075e310c7b7c32e74047a028029060cb6514f4261d18",
            ],
        ),
        (
            "crop_gray_160x120",
            EditDesc::CropGrayscale { w_in: 160, h_in: 120, x0: 21, y0: 13, cw: 97, ch: 71 },
            [
                "31d7211ee806a31350bffc4401e9ee934de94be69ca137c81651e98e56166652",
                "a977c22714a9bdf4df468c23f6f7eeb841953e60694d39d2dcac3b17fd2e8a7a",
            ],
        ),
        (
            "crop_blur_64x48",
            EditDesc::CropBoxBlur { w_in: 64, h_in: 48, channels: 3, x0: 7, y0: 5, cw: 34, ch: 26 },
            [
                "751b2374f963f94657b086eed6d82054d413db49615a7c4a92ede86e868e1615",
                "a34149994ffe2c8253bdde5ff2535464bdba2713834641d6f83edc4322e5ee3c",
            ],
        ),
        (
            "crop_blur_160x120",
            EditDesc::CropBoxBlur {
                w_in: 160,
                h_in: 120,
                channels: 3,
                x0: 21,
                y0: 13,
                cw: 97,
                ch: 71,
            },
            [
                "76a3e601ccc311b45383224cd3c45059ef775daac5f1c965328ce7a9d5011a0b",
                "fea89a8535bb1b411bfb73fed55c945043b43ebc2f693b0cc6dcf6224956df82",
            ],
        ),
        (
            "crop_resize_64x48",
            EditDesc::CropResize {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 8,
                y0: 6,
                cw: 40,
                ch: 30,
                w_out: 19,
                h_out: 13,
            },
            [
                "83a8e7a75638cf4b149ad4ea32831f3e45eb7121c7fc5bce58b7779c44812bfc",
                "85977b0dd48c37d30950d90c3af6fbec328bb8af660f4d6441838c0fbe1bb0e9",
            ],
        ),
        (
            "crop_resize_160x120",
            EditDesc::CropResize {
                w_in: 160,
                h_in: 120,
                channels: 3,
                x0: 20,
                y0: 10,
                cw: 100,
                ch: 80,
                w_out: 61,
                h_out: 47,
            },
            [
                "fd4cc74244a61e20b67505783f750c2044b38c4940180892328f15bb99c2e65b",
                "8211a704668f25f077154ea05ae7d300e1d9c3f49b3630c7845dd7efe5958109",
            ],
        ),
        ("crop_down2_64x48", cdown(64, 48, 7, 5, 32, 24, 2), [
                "12e5b604b5065c072ce95f25d75b48bfbd081f36330ae8083a3e990169fdcbe4",
                "90b0ecf778d6055cc7f049638c38623e72bba099341cb2bacdf45fd724633635",
            ]),
        ("crop_down4_64x48", cdown(64, 48, 7, 5, 32, 24, 4), [
                "9cf950275d84edb5a21a30fc43774bd4f9240f0825dca0ee821401457fe7cdee",
                "b40f56afd442da98832761522f9de2593a7a0980ba6b87bb6ec47bed9afac1d2",
            ]),
        ("crop_down8_64x48", cdown(64, 48, 7, 5, 32, 24, 8), [
                "bc66c59d6a2017fcf4e449ff7e0962071d9bc099d57ad02a7690c83ebe878ef5",
                "692f159311848b018c59bdaed5222a7e29be6857ca8f935f759f3553f849af45",
            ]),
        ("crop_down2_160x120", cdown(160, 120, 21, 13, 96, 72, 2), [
                "c0ec94ea5a70436cf675a5946929b73f29977004b40d4948080235f4b588a572",
                "7ec2608222fb487ddb34047edce43bc117bf0d77cf20cb8c9b17fa9e6fa43d3c",
            ]),
        ("crop_down4_160x120", cdown(160, 120, 21, 13, 96, 72, 4), [
                "6d8b6e9c422881e6a019c90203fd8f695fcd337c204b051578c49a7adcedea2a",
                "7121424bd79adafab1e0b90e2bfef083c7dfe588c4aad737857f64e7addc1a02",
            ]),
        ("crop_down8_160x120", cdown(160, 120, 21, 13, 96, 72, 8), [
                "e017d3325cdc9526c7760234b3f649d8cba629518ce0132034b54eb422992db2",
                "e4e09cd6f1d0144fe61c4c61c799836669175a7e31cc16332b8bf7e1520e6806",
            ]),
    ];

    let (pk, sk) = mldsa::keypair_from_seed(&[0x6Bu8; mldsa::SEED_BYTES]);
    let mut mismatches = 0usize;
    for (name, desc, expected) in &cases {
        for (zi, zk_mode) in [false, true].into_iter().enumerate() {
            let p = edit_profile_for_geometry(desc, zk_mode)
                .unwrap_or_else(|| panic!("no derived profile for {name} zk={zk_mode}"));
            let n = desc.input_len().unwrap();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
            let v: Vec<u8> = (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as u8
                })
                .collect();
            let f = pack_image(&v, &p.camera.params);
            let blind = zk_mode.then_some([0x3Cu8; zk::SECRET_SEED_BYTES]);
            let (u_v, t_v) =
                commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, blind.as_ref(), 4);
            let msg = CameraSignedMsg::from_edit_profile(&p, desc, u_v.clone());
            let sig = msg.sign_deterministic(&sk);

            let mut bytes_by_threads = Vec::new();
            let mut w_out = Vec::new();
            for th in [1usize, 4] {
                let mut rng = zk::Shake256Rng::from_seed(
                    b"stele-new-edits-golden-v1",
                    &[0x4Du8; zk::SECRET_SEED_BYTES],
                );
                let (w, proof, _) = prove_edit_compressed_with_blinding_rng_and_timings(
                    &p,
                    &f,
                    &u_v,
                    &t_v,
                    blind.as_ref(),
                    &pk,
                    &sig,
                    desc,
                    &mut rng,
                    th,
                )
                .unwrap_or_else(|e| panic!("prove {name} zk={zk_mode}: {e:?}"));
                w_out = w;
                bytes_by_threads.push(proof.to_bytes(&p));
            }
            assert_eq!(
                bytes_by_threads[0], bytes_by_threads[1],
                "{name} zk={zk_mode}: proof bytes depend on the thread count"
            );
            let bytes = &bytes_by_threads[0];
            assert!(
                verify_edit_compressed_with_timings(&p, &msg, &pk, &sig, desc, &w_out, bytes, 1).0,
                "honest verify failed for {name} zk={zk_mode}"
            );

            let mut xof = Shake256::new();
            xof.absorb(b"stele-new-edits-golden-digest-v1");
            xof.absorb(bytes);
            let mut d = [0u8; 32];
            xof.squeeze(&mut d);
            let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
            if hex != expected[zi] {
                eprintln!(
                    "GOLDEN-MISMATCH new_edits_proof_digests_golden {name} zk={zk_mode} expected={} actual={hex}",
                    expected[zi]
                );
                mismatches += 1;
            }
        }
    }
    assert_eq!(mismatches, 0, "new-edit proof digests changed");
}

/// Pinned proof digests for tone statements (four curves, full frame and an unaligned window, at
/// 64x48, 160x120 and 640x480), non-ZK and ZK, under fixed seeds. Every case is proven at 1 and 4
/// threads (identical bytes) and verified.
#[test]
fn tone_proof_digests_golden() {
    use crate::compress::{
        prove_edit_compressed_with_blinding_rng_and_timings, verify_edit_compressed_with_timings,
    };
    use crate::xof::Shake256;

    // Expected digests in the order of `tone_descs`, `[non-ZK, ZK]` per statement.
    let expected: &[(&str, [&str; 2])] = &[
        ("tone-full-brightness:32-64x48", [
            "a765ffc3ae929c8eea71a4c0504dedcde5bbda90a1ac6e2e0ce700772ce0b9af",
            "1596cc114d42b3c9dcb2ce0e43d865195844b99ec63ff60f1e9b45c9e8bebd88",
        ]),
        ("tone-crop-brightness:32-64x48", [
            "8e22907104cb0f034cfa4f711a4d8c8591a599229cb325237d151be800c2c718",
            "1190a678c8919a03690bcb8b943c5cee8ce61b07f418981b7a4672febcdbd313",
        ]),
        ("tone-full-contrast:3/2-64x48", [
            "69893e5dfd49b9d22e76bf109f6d7e9d5fa83d897c0c4343d8b98dbdf0de34b6",
            "a9e939c64831d3cc0c120c549b301d0adcbdee71b852e76341715cccfeaa76ce",
        ]),
        ("tone-crop-contrast:3/2-64x48", [
            "7f585af2b6dd3ec867127b6f4931a906aac435b096e2609b81c714a79b66c02f",
            "8dc7077c93874f5c2b4830c902a581f7ce7582ca6860051bfc4cf2e19f32001c",
        ]),
        ("tone-full-gamma:1/2-64x48", [
            "ba9bc4d66c37713fb2c0aa62ce8510cbd892c3ae8fd34ce8bf233c400ec51ea7",
            "a3f93c7a023251fc47ed8e2baad5cba2a33eef83168c5f2a4f1264511775c9a7",
        ]),
        ("tone-crop-gamma:1/2-64x48", [
            "f540eb34b3ad83eeb91d332ee60d18c30739f1aee26994cf0037da6b586b303a",
            "36c3fab1b6d8b20a676e304e160c31cb632d294fc36b2cd1c9b47ab212cfda2c",
        ]),
        ("tone-full-levels:16/235-64x48", [
            "cd4eeebe90fbf2428e661e4ea0af1d42293cdbe9b7765dcd0ad28e74a0479e07",
            "accdc4dd011175348dfd430e2d5dcb358998e9cd8a8ebd38869bfde71fef2df1",
        ]),
        ("tone-crop-levels:16/235-64x48", [
            "4b8d3b42e5329317f075be29582331882e60e17ecbbb2b1283d85e8b6d6054f9",
            "e5b23e15d5539aa7094a0828b39c22b4c087995b5531e797f87d72c476bc37f9",
        ]),
        ("tone-full-brightness:32-160x120", [
            "9819641bda7e62ed580c14e59da82402d9fdc4566c2780e8fb1810971a4ee5ba",
            "54b3b618b5b1d3286d6fac05ffe4480b5b958ab42df7aa824b20a92b2751cab5",
        ]),
        ("tone-crop-brightness:32-160x120", [
            "557abb54f55181542e66feb28656163bc967bd15f27898b319550c51edc9674c",
            "bd61476c28b2feccdac8a1755f24237c47dea1480e48935cb3ed3165527842f3",
        ]),
        ("tone-full-contrast:3/2-160x120", [
            "7ae4d8767c21027cc3fa988e9ba894aa835535dc4d8cba459dbbbf51e6f7672d",
            "22d07eba5505f46693c9359ff06a0c097f981e6704046c2527d54a9244cc8b7d",
        ]),
        ("tone-crop-contrast:3/2-160x120", [
            "08d0097d9737284a0958f427b20813623a34764de2ab8f5cd1f3cc9deaaadbbb",
            "4116639972c6e88d3a3778e08786470211647112e7eee1c40d0525ef2f90b95e",
        ]),
        ("tone-full-gamma:1/2-160x120", [
            "6d633ea1b80f2c30241b0e2efa3d2ad7336fa3f33bb558abb8acd27b175595bc",
            "65ccbee1de4572044bc6b81aae7f868973dc0003bcfa805199985a1e9f8ad972",
        ]),
        ("tone-crop-gamma:1/2-160x120", [
            "13d9acfbc9db3604e320e6b9fbca225ba75d9c3c31592a6fd60f887153073184",
            "6c0d26c694d008adb81524d9efa015f8156bbadc58d5b246a9bee84be640e8c4",
        ]),
        ("tone-full-levels:16/235-160x120", [
            "a57dd2051975d9afd1bc402ae9ca137a55605173b628582ea990148901953427",
            "9494a0cb7ee7d06a2e8b1ee943e5830fec9ea26f89847c1f8f6ac62424eadef9",
        ]),
        ("tone-crop-levels:16/235-160x120", [
            "3ddbf9dcf23696b3cdff4363c2e113bab863b689afa7dcd9f22398e18846be31",
            "6ca86005639878b77f71c863f0ca6c1e52912014dc125e2a3d39cb0dc4b4c1dc",
        ]),
        ("tone-full-brightness:32-640x480", [
            "0e667bac740666aad5d4db03653393cfb3c9f5d43f8b7f9ba0d85af270778977",
            "0fc98afbdc27e3f849b2b2bc14dd06e7ff33f63177b042f9ffbd0e261c02e3f5",
        ]),
        ("tone-crop-brightness:32-640x480", [
            "675536ebfb376e108b90cbcb609d45643c94a1e205803048bf723313c3300d8b",
            "f14a97cb22b81312eb7ae4bcd0f519414957ed55a1f7a7dea3e8db6212a374d6",
        ]),
        ("tone-full-contrast:3/2-640x480", [
            "a8171e6348a954eb7a751f25407db17093afa4be695f3096f4f532ee38a51242",
            "f64351f3f87717a2d082551fb8659d5a4ca8538d5162a4f8d5e2bd265315bbe3",
        ]),
        ("tone-crop-contrast:3/2-640x480", [
            "d5f91bea14cacbd88e98c29b317d4e63f6ad9f9c84e94906f83ee81cfd99ab69",
            "43caf128227330a4ec926a4672d3daa56d10c708d798a9a5c600e90a3f0f1849",
        ]),
        ("tone-full-gamma:1/2-640x480", [
            "eb4e48b8f2adeaad76133abdc2a153b23a2eb68ecc5a8d0a8fc5f6fc722f0ff7",
            "14de1b2c9d55492a2735c34e167c73712a5fcc0138a1d850ecb749e8cf10664f",
        ]),
        ("tone-crop-gamma:1/2-640x480", [
            "bda5b6f84428dbeb734f950ac37085c0343ed968bc93c451651075eb737e041c",
            "e6c5490524bc1c7d569e719e45a690f8bbb800d91c08bba20a62cb9be540b47b",
        ]),
        ("tone-full-levels:16/235-640x480", [
            "317e8df5038e210bcb593886ec791c050775bb5021c5b821b1bcc87cec553b1d",
            "f6fbe653c9c2cd7ae99b8d8d3f77cd84439d9073de173804c6ed2bc892154a86",
        ]),
        ("tone-crop-levels:16/235-640x480", [
            "0d453ef2e813904750d19aaebbcbb48fee402079421ae5a5ac85e0d4ff712a5b",
            "de1a5bed8746f19701eb5bf402046426821668ab6b7fa4768946a973f3e1d9ea",
        ]),
    ];

    let (pk, sk) = mldsa::keypair_from_seed(&[0x7Au8; mldsa::SEED_BYTES]);
    let mut mismatches = 0usize;
    let mut idx = 0usize;
    for (w, h) in [(64usize, 48usize), (160, 120), (640, 480)] {
        for (name, desc) in tone_descs(w, h) {
            let name = format!("{name}-{w}x{h}");
            let exp = expected[idx].1;
            assert_eq!(expected[idx].0, name, "expected digest table out of order");
            idx += 1;
            for (zi, zk_mode) in [false, true].into_iter().enumerate() {
                let p = edit_profile_for_geometry(&desc, zk_mode)
                    .unwrap_or_else(|| panic!("no derived profile for {name} zk={zk_mode}"));
                let v = tone_test_image(&desc);
                let f = pack_image(&v, &p.camera.params);
                let blind = zk_mode.then_some([0x3Cu8; zk::SECRET_SEED_BYTES]);
                let (u_v, t_v) =
                    commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, blind.as_ref(), 4);
                let msg = CameraSignedMsg::from_edit_profile(&p, &desc, u_v.clone());
                let sig = msg.sign_deterministic(&sk);

                let mut bytes_by_threads = Vec::new();
                let mut w_out = Vec::new();
                for th in [1usize, 4] {
                    let mut rng = zk::Shake256Rng::from_seed(
                        b"stele-tone-golden-v1",
                        &[0x4Eu8; zk::SECRET_SEED_BYTES],
                    );
                    let (w_r, proof, _) = prove_edit_compressed_with_blinding_rng_and_timings(
                        &p,
                        &f,
                        &u_v,
                        &t_v,
                        blind.as_ref(),
                        &pk,
                        &sig,
                        &desc,
                        &mut rng,
                        th,
                    )
                    .unwrap_or_else(|e| panic!("prove {name} zk={zk_mode}: {e:?}"));
                    w_out = w_r;
                    bytes_by_threads.push(proof.to_bytes(&p));
                }
                assert_eq!(
                    bytes_by_threads[0], bytes_by_threads[1],
                    "{name} zk={zk_mode}: proof bytes depend on the thread count"
                );
                let bytes = &bytes_by_threads[0];
                for th in [1usize, 4] {
                    assert!(
                        verify_edit_compressed_with_timings(&p, &msg, &pk, &sig, &desc, &w_out, bytes, th)
                            .0,
                        "honest verify failed for {name} zk={zk_mode} threads={th}"
                    );
                }

                let mut xof = Shake256::new();
                xof.absorb(b"stele-tone-golden-digest-v1");
                xof.absorb(bytes);
                let mut d = [0u8; 32];
                xof.squeeze(&mut d);
                let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
                if hex != exp[zi] {
                    eprintln!(
                        "GOLDEN-MISMATCH tone_proof_digests_golden {name} zk={zk_mode} expected={} actual={hex}",
                        exp[zi]
                    );
                    mismatches += 1;
                }
            }
        }
    }
    assert_eq!(idx, expected.len());
    assert_eq!(mismatches, 0, "tone proof digests changed");
}

/// Benchmark statement `label` on a `w x h x 3` capture: the additional edits on the shared crop
/// window (12 MP `(992, 752, 2000, 1504)`, 30 MP `(1488, 1248, 3008, 2512)`), rotations and
/// downscales of the full frame, tone curves on the full frame or the crop window, and the
/// crop, redaction, grayscale and box-blur statements of the real captures.
fn gate_statement(label: &str, w: usize, h: usize) -> EditDesc {
    use crate::tone::ToneCurve;
    let (x0, y0, cw, ch) = match (w, h) {
        (4000, 3000) => (992, 752, 2000, 1504),
        (6000, 5000) => (1488, 1248, 3008, 2512),
        _ => ((w - w / 2) / 2, (h - h / 2) / 2, w / 2, h / 2),
    };
    let full = |rot| EditDesc::CropRotate { w_in: w, h_in: h, channels: 3, x0: 0, y0: 0, cw: w, ch: h, rot };
    let cdown = |f: usize| EditDesc::CropDownscale {
        w_in: w,
        h_in: h,
        channels: 3,
        x0,
        y0,
        cw: cw / f * f,
        ch: ch / f * f,
        factor: f,
    };
    let tone = |c: &str, crop: bool| {
        let curve = ToneCurve::parse(c).unwrap();
        if crop {
            EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0, y0, cw, ch, curve }
        } else {
            EditDesc::Tone { w_in: w, h_in: h, channels: 3, x0: 0, y0: 0, cw: w, ch: h, curve }
        }
    };
    match label {
        "rotate90" => full(90),
        "rotate180" => full(180),
        "rotate270" => full(270),
        "crop_rotate90" => EditDesc::CropRotate { w_in: w, h_in: h, channels: 3, x0, y0, cw, ch, rot: 90 },
        "down4" => EditDesc::Downscale { w_in: w, h_in: h, channels: 3, factor: 4 },
        "down8" => EditDesc::Downscale { w_in: w, h_in: h, channels: 3, factor: 8 },
        "crop_gray" => EditDesc::CropGrayscale { w_in: w, h_in: h, x0, y0, cw, ch },
        "crop_blur" => EditDesc::CropBoxBlur { w_in: w, h_in: h, channels: 3, x0, y0, cw, ch },
        "crop_resize" => EditDesc::CropResize {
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
        "crop_down2" => cdown(2),
        "crop_down4" => cdown(4),
        "crop_down8" => cdown(8),
        "crop tone contrast:3/2" => tone("contrast:3/2", true),
        "crop" => EditDesc::Crop { w_in: w, h_in: h, channels: 3, x0: w / 4, y0: h / 4, cw: w / 2, ch: h / 2 },
        "redact" => EditDesc::redact_mid_grey(w, h, 3, w / 4, h / 4, w / 2, h / 2),
        "gray" => EditDesc::Grayscale { w_in: w, h_in: h },
        "blur" => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
        other => tone(other.strip_prefix("tone ").expect("statement label"), false),
    }
}

/// The zero-abort gate keeps every benchmark profile: each registered ZK profile and each derived
/// profile of the additional-edit benchmarks (12 MP and 30 MP) and of the real-capture
/// geometries (including 60 MP) passes it, and the derived profiles are unchanged (edit digests
/// pinned, so their proofs stay byte-identical). The 30 MP ZK box-blur chain is the largest one.
#[test]
fn zero_abort_gate_accepts_every_benchmark_profile() {
    for &id in REGISTERED_EDIT_PROFILE_IDS {
        let p = registered_edit_profile(id).unwrap();
        match zero_abort_chain(&p) {
            Some(c) => assert!(p.is_zk() && c.holds(), "{}: {c:?}", id.name()),
            None => assert!(!p.is_zk(), "{}: no chain", id.name()),
        }
    }
    let blur = registered_edit_profile(ProfileId::HonestCameraBoxBlur30MpZk).unwrap();
    let c = zero_abort_chain(&blur).unwrap();
    assert_eq!((c.z_v1, c.z_rem1, c.root_other), (2_064, Some(258), 512));
    assert_eq!(c.b, vec![2_064, 3_677, 2_758, 2_327, 2_618, 4_909, 1_885_056]);

    let pins: &[(&str, usize, usize, bool, &str)] = &[
        ("rotate90", 4000, 3000, false, "1e5116bffe6de62e"),
        ("rotate180", 4000, 3000, false, "1e5116bffe6de62e"),
        ("rotate270", 4000, 3000, false, "1e5116bffe6de62e"),
        ("crop_rotate90", 4000, 3000, false, "1e5116bffe6de62e"),
        ("down4", 4000, 3000, false, "22c302b9a88b4c41"),
        ("down8", 4000, 3000, false, "a41e872a9c5a4e30"),
        ("crop_gray", 4000, 3000, false, "547a64c8e57ee652"),
        ("crop_blur", 4000, 3000, false, "8ab02d7f83c89fb8"),
        ("crop_resize", 4000, 3000, false, "76ff36ae43ad0977"),
        ("crop_down2", 4000, 3000, false, "d69c3781b0afeba7"),
        ("crop_down4", 4000, 3000, false, "d2de764604d56733"),
        ("crop_down8", 4000, 3000, false, "e8b0645d454e6707"),
        ("tone brightness:32", 4000, 3000, false, "679872cd8a0bbe01"),
        ("tone contrast:3/2", 4000, 3000, false, "679872cd8a0bbe01"),
        ("tone gamma:1/2", 4000, 3000, false, "83c16949dc36675e"),
        ("tone levels:16/235", 4000, 3000, false, "b74d6a9f17ae63c5"),
        ("crop tone contrast:3/2", 4000, 3000, false, "5265817f9ec71d02"),
        ("rotate90", 4000, 3000, true, "195f8961ba5400b2"),
        ("rotate180", 4000, 3000, true, "195f8961ba5400b2"),
        ("rotate270", 4000, 3000, true, "195f8961ba5400b2"),
        ("crop_rotate90", 4000, 3000, true, "195f8961ba5400b2"),
        ("down4", 4000, 3000, true, "e1cfa85f61fa3630"),
        ("down8", 4000, 3000, true, "88444190787ee2f4"),
        ("crop_gray", 4000, 3000, true, "8e2f71204071a493"),
        ("crop_blur", 4000, 3000, true, "deb5530a53c26d49"),
        ("crop_resize", 4000, 3000, true, "ba04c56942fbb513"),
        ("crop_down2", 4000, 3000, true, "caa94dc24182436a"),
        ("crop_down4", 4000, 3000, true, "857dfdce6c277356"),
        ("crop_down8", 4000, 3000, true, "609b131512b3bb44"),
        ("tone brightness:32", 4000, 3000, true, "f0554344f16b050e"),
        ("tone contrast:3/2", 4000, 3000, true, "f0554344f16b050e"),
        ("tone gamma:1/2", 4000, 3000, true, "ec629533d9a7cd06"),
        ("tone levels:16/235", 4000, 3000, true, "2169a79fb92b8490"),
        ("crop tone contrast:3/2", 4000, 3000, true, "9f36c1a16b756f19"),
        ("rotate90", 6000, 5000, false, "b531a02b7c3fe3b5"),
        ("rotate180", 6000, 5000, false, "b531a02b7c3fe3b5"),
        ("rotate270", 6000, 5000, false, "b531a02b7c3fe3b5"),
        ("crop_rotate90", 6000, 5000, false, "b531a02b7c3fe3b5"),
        ("down4", 6000, 5000, false, "3222acdf91a31e7e"),
        ("down8", 6000, 5000, false, "82fca1f2284f6533"),
        ("crop_gray", 6000, 5000, false, "b2295342ebcd0a4c"),
        ("crop_blur", 6000, 5000, false, "3576e31fc2da8836"),
        ("crop_resize", 6000, 5000, false, "41f9a846334a14e8"),
        ("crop_down2", 6000, 5000, false, "5096aa3d23e65ecc"),
        ("crop_down4", 6000, 5000, false, "d1390263c939477e"),
        ("crop_down8", 6000, 5000, false, "640be78ed0d49ea1"),
        ("tone brightness:32", 6000, 5000, false, "01efb9084df62265"),
        ("tone contrast:3/2", 6000, 5000, false, "01efb9084df62265"),
        ("tone gamma:1/2", 6000, 5000, false, "99beaffa3660be91"),
        ("tone levels:16/235", 6000, 5000, false, "460c8e1f4b3c023f"),
        ("crop tone contrast:3/2", 6000, 5000, false, "641c5afedfd81f2f"),
        ("rotate90", 6000, 5000, true, "621bbb103da89a99"),
        ("rotate180", 6000, 5000, true, "621bbb103da89a99"),
        ("rotate270", 6000, 5000, true, "621bbb103da89a99"),
        ("crop_rotate90", 6000, 5000, true, "621bbb103da89a99"),
        ("down4", 6000, 5000, true, "430cb18323ede79f"),
        ("down8", 6000, 5000, true, "dd409554aaf64060"),
        ("crop_gray", 6000, 5000, true, "23e05db14e6fca4a"),
        ("crop_blur", 6000, 5000, true, "8d2830de86355a3c"),
        ("crop_resize", 6000, 5000, true, "ab7125c6c503933a"),
        ("crop_down2", 6000, 5000, true, "64acee7229ff0c5f"),
        ("crop_down4", 6000, 5000, true, "deacc44144a41cf1"),
        ("crop_down8", 6000, 5000, true, "c89698c03bc27da2"),
        ("tone brightness:32", 6000, 5000, true, "6dbe28d55bafac78"),
        ("tone contrast:3/2", 6000, 5000, true, "6dbe28d55bafac78"),
        ("tone gamma:1/2", 6000, 5000, true, "dfd69c95eda68b6b"),
        ("tone levels:16/235", 6000, 5000, true, "cce9f7311e0d2e13"),
        ("crop tone contrast:3/2", 6000, 5000, true, "73daf06004009dbe"),
        ("crop", 9504, 6320, false, "0f899d9aa06388c7"),
        ("redact", 9504, 6320, false, "95b7b3f8e13965e7"),
        ("gray", 9504, 6320, false, "87cf7a87ebcce025"),
        ("blur", 9504, 6320, false, "2ac2a51064238e58"),
        ("crop", 9504, 6320, true, "1e3e4bd2d9c2e16f"),
        ("redact", 9504, 6320, true, "de3c7e945a14e739"),
        ("gray", 9504, 6320, true, "306fb5dae67e59a1"),
        ("blur", 9504, 6320, true, "74860e986017d3da"),
        ("crop", 4128, 2752, false, "46250a54f517b20e"),
        ("redact", 4128, 2752, false, "296a669c8b104e75"),
        ("gray", 4128, 2752, false, "d6297d265dab461b"),
        ("blur", 4128, 2752, false, "4409d2eab1390d21"),
        ("crop", 4128, 2752, true, "669b54cee2a6bc44"),
        ("redact", 4128, 2752, true, "db951f7fc9f5944e"),
        ("gray", 4128, 2752, true, "2c740fb84eaa93fd"),
        ("blur", 4128, 2752, true, "bb4f46c1f2f281a5"),
        ("crop", 4080, 3072, false, "1362c23ef1cac7a3"),
        ("redact", 4080, 3072, false, "a6b94571c7c9c512"),
        ("gray", 4080, 3072, false, "66dc612d685e475a"),
        ("blur", 4080, 3072, false, "c0d7d4f85a307267"),
        ("crop", 4080, 3072, true, "97316e70e95a0095"),
        ("redact", 4080, 3072, true, "e25fc35735468bdd"),
        ("gray", 4080, 3072, true, "f389d6359cf9a6a1"),
        ("blur", 4080, 3072, true, "f396d724780e55ab"),
        ("crop", 4032, 3024, false, "99f9536279260e78"),
        ("redact", 4032, 3024, false, "a347d7b2b980f79a"),
        ("gray", 4032, 3024, false, "fc86ede659147417"),
        ("blur", 4032, 3024, false, "e33760fc2755cedf"),
        ("crop", 4032, 3024, true, "8eeec045bcc71050"),
        ("redact", 4032, 3024, true, "c4e53187bf48ad8f"),
        ("gray", 4032, 3024, true, "a4441361402b9cd6"),
        ("blur", 4032, 3024, true, "c5926ec9028e7902"),
    ];
    for &(label, w, h, zk, digest) in pins {
        let desc = gate_statement(label, w, h);
        let p = edit_profile_for_geometry(&desc, zk)
            .unwrap_or_else(|| panic!("{label} {w}x{h} zk={zk}: no profile"));
        let hex: String = p.edit_digest[..8].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, digest, "{label} {w}x{h} zk={zk}: edit digest changed");
        assert_eq!(zero_abort_chain(&p).is_some_and(|c| c.holds()), zk, "{label} {w}x{h} zk={zk}");
    }
}

/// The gate rejects a ZK design whose fold schedule is structurally valid but whose worst-case
/// chain overflows the 16-bit witnesses (a small root split base with a wide Fold 1), both in
/// [`build_edit_profile`] and in the chain itself.
#[test]
fn zero_abort_gate_rejects_overflowing_chain() {
    let base = registered_design(ProfileId::HonestCameraCrop30MpZk).unwrap();
    assert!(build_edit_profile(&base).is_some());
    let ranks = [(18, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)];
    let mut rejected = 0usize;
    for split_base_v in [256i64, 384, 512] {
        for r_sched in [[64, 16, 9, 6, 5, 4], [64, 22, 12, 7, 5, 5], [64, 32, 16, 8, 6, 5]] {
            let d = ProfileDesign {
                split_base_v,
                schedule: ScheduleDesign::Zk { r_sched, ranks, kappa_term: 26, kappa_mu: 17 },
                ..base.clone()
            };
            let root = build_root(&d).unwrap();
            let Some(s) = build_schedule(&d, root.n_0, root.cfg.beta_0) else {
                continue;
            };
            let chain = zero_abort_chain_from_parts(
                d.camera.params.r,
                &root.cfg,
                root.params_rem.as_ref().map(|pr| pr.r),
                &s,
            )
            .unwrap();
            if chain.holds() {
                assert!(build_edit_profile(&d).is_some(), "{split_base_v} {r_sched:?}");
            } else {
                assert!(chain.b.iter().zip(&chain.limit).any(|(b, l)| b > l));
                assert!(build_edit_profile(&d).is_none(), "{split_base_v} {r_sched:?}: {chain:?}");
                rejected += 1;
            }
        }
    }
    // Split base 256 with arities (64, 16, 9, 6, 5, 4) gives B = (8256, 24768, 18576, 15674,
    // 17633, 33062, ...): Fold 5 overflows 2^15 - 1.
    assert!(rejected > 0, "no structurally valid overflowing design was found");
}
