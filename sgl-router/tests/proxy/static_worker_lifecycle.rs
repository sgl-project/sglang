// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::process::Command;

#[test]
fn static_worker_lifecycle_through_the_router_binary() {
    let router = std::env::var_os("SGL_ROUTER_BINARY")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_sgl-router").into());
    let python = if cfg!(windows) { "python" } else { "python3" };
    let output = Command::new(python)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/proxy/static_worker_lifecycle.py"
        ))
        .arg(router)
        .output()
        .expect("start the static worker lifecycle fixture");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    print!("{stdout}");
}
