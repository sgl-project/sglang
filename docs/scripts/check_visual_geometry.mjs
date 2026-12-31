#!/usr/bin/env node
// Cross-component live-Mintlify visual geometry, contrast, responsive container,
// overlay containment, and 2x Retina rendered-ink regression gate for SGLang Cookbook.
//
// Usage:
//   BASE_URL=http://localhost:3360 node docs/scripts/check_visual_geometry.mjs
// Optional env vars:
//   PLAYWRIGHT_PATH  path to playwright or playwright-core package/entry
//   CHROMIUM_PATH    path to Chromium executable (falls back to Playwright default)
//   SCREENSHOT_DIR   directory to save 2x Retina verification screenshots

import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { inflateSync } from "node:zlib";

const BASE_URL = (process.env.BASE_URL || "http://localhost:3000").replace(/\/+$/, "");
const SCREENSHOT_DIR = process.env.SCREENSHOT_DIR || "";
if (SCREENSHOT_DIR) mkdirSync(SCREENSHOT_DIR, { recursive: true });

const require = createRequire(import.meta.url);
const loadPlaywright = async () => {
  const candidates = [
    process.env.PLAYWRIGHT_PATH,
    "playwright-core",
    "playwright",
  ].filter(Boolean);
  for (const mod of candidates) {
    try {
      return require(mod);
    } catch {
      try {
        return await import(mod);
      } catch {
        // Try next candidate
      }
    }
  }
  throw new Error(
    "Could not load playwright or playwright-core. Install it or set PLAYWRIGHT_PATH.",
  );
};

// ---- Pure-Node PNG RGBA decoder (8-bit RGB/RGBA, PNG scanline filters 0-4) ----
const pngFilter4 = (a, b, c) => {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
};

const decodePng = (buf) => {
  if (buf.readUInt32BE(0) !== 0x89504e47) throw new Error("Not a PNG buffer");
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatChunks = [];
  while (offset < buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.toString("ascii", offset + 4, offset + 8);
    const data = buf.subarray(offset + 8, offset + 8 + len);
    offset += 12 + len;
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === "IDAT") {
      idatChunks.push(data);
    } else if (type === "IEND") {
      break;
    }
  }
  if (bitDepth !== 8 || (colorType !== 6 && colorType !== 2)) {
    throw new Error(`Unsupported PNG format bitDepth=${bitDepth} colorType=${colorType}`);
  }
  const bpp = colorType === 6 ? 4 : 3;
  const raw = inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const out = Buffer.alloc(width * height * 4);
  const prev = Buffer.alloc(stride);
  const curr = Buffer.alloc(stride);
  let pos = 0;
  for (let y = 0; y < height; y += 1) {
    const filter = raw[pos++];
    for (let i = 0; i < stride; i += 1) {
      const x = raw[pos++];
      const a = i >= bpp ? curr[i - bpp] : 0;
      const b = prev[i];
      const c = i >= bpp ? prev[i - bpp] : 0;
      let val = x;
      if (filter === 1) val = (x + a) & 0xff;
      else if (filter === 2) val = (x + b) & 0xff;
      else if (filter === 3) val = (x + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) val = (x + pngFilter4(a, b, c)) & 0xff;
      curr[i] = val;
    }
    for (let x = 0; x < width; x += 1) {
      const si = x * bpp;
      const di = (y * width + x) * 4;
      out[di] = curr[si];
      out[di + 1] = curr[si + 1];
      out[di + 2] = curr[si + 2];
      out[di + 3] = bpp === 4 ? curr[si + 3] : 255;
    }
    curr.copy(prev);
  }
  return { width, height, data: out };
};

// Measure true non-background ink vertical center inside an element's 2x Retina screenshot.
// Samples interior background away from borders (`insetPx` from every edge).
const measureInkBounds = (png, { insetX = 4, insetY = 4, xStart = null, xEnd = null, bgThreshold = 26 } = {}) => {
  const { width, height, data } = png;
  const x0 = xStart === null ? Math.min(insetX, Math.floor(width / 4)) : Math.max(0, Math.floor(xStart));
  const x1 = xEnd === null ? Math.max(x0 + 1, width - insetX) : Math.min(width, Math.ceil(xEnd));
  const y0 = Math.min(insetY, Math.floor(height / 4));
  const y1 = Math.max(y0 + 1, height - insetY);

  // Sample 4 interior corners to determine the element's local fill background.
  const samples = [
    [x0, y0],
    [x1 - 1, y0],
    [x0, y1 - 1],
    [x1 - 1, y1 - 1],
  ].map(([sx, sy]) => {
    const idx = (sy * width + sx) * 4;
    return [data[idx], data[idx + 1], data[idx + 2]];
  });
  const bg = [0, 1, 2].map((ch) => {
    const vals = samples.map((s) => s[ch]).sort((a, b) => a - b);
    return Math.round((vals[1] + vals[2]) / 2);
  });

  let minY = height;
  let maxY = -1;
  let inkPixels = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const idx = (y * width + x) * 4;
      const dr = Math.abs(data[idx] - bg[0]);
      const dg = Math.abs(data[idx + 1] - bg[1]);
      const db = Math.abs(data[idx + 2] - bg[2]);
      if (Math.max(dr, dg, db) >= bgThreshold) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        inkPixels += 1;
      }
    }
  }
  if (inkPixels === 0) return null;
  const inkCenterY = (minY + maxY) / 2;
  const boxCenterY = (height - 1) / 2;
  return {
    width,
    height,
    minY,
    maxY,
    inkCenterY,
    boxCenterY,
    deltaPx: inkCenterY - boxCenterY,
    inkPixels,
  };
};

// ---- WCAG 2.1 contrast helper ----
const parseRgba = (str) => {
  const m = String(str || "").match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)/i);
  if (!m) return null;
  return { r: Number(m[1]), g: Number(m[2]), b: Number(m[3]), a: m[4] === undefined ? 1 : Number(m[4]) };
};
const relLum = ({ r, g, b }) => {
  const f = (c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
};
const contrastRatio = (fgStr, bgStr) => {
  const fg = parseRgba(fgStr);
  const bg = parseRgba(bgStr);
  if (!fg || !bg) return 0;
  const l1 = relLum(fg);
  const l2 = relLum(bg);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
};

// ---- Test runner state ----
const results = [];
const record = (name, ok, detail) => {
  results.push({ name, ok, detail });
  const mark = ok ? "PASS" : "FAIL";
  console.log(`[${mark}] ${name}${detail ? ` — ${detail}` : ""}`);
};

const saveShot = async (locatorOrPage, filename) => {
  if (!SCREENSHOT_DIR) return;
  await locatorOrPage.screenshot({ path: join(SCREENSHOT_DIR, filename) });
};

const setTheme = async (page, dark) => {
  await page.evaluate((isDark) => {
    const root = document.documentElement;
    root.classList.toggle("dark", isDark);
    root.classList.toggle("light", !isDark);
    root.setAttribute("data-theme", isDark ? "dark" : "light");
    root.style.colorScheme = isDark ? "dark" : "light";
  }, dark);
  await page.waitForTimeout(180);
};

const gotoPage = async (page, route, dark = false, waitSelector = "#content-area") => {
  await page.goto(`${BASE_URL}${route}`, { waitUntil: "domcontentloaded", timeout: 45000 });
  await page.waitForSelector(waitSelector, { timeout: 25000 });
  await page.evaluate(() => document.fonts && document.fonts.ready);
  await setTheme(page, dark);
};

const checkNoPageOverflow = async (page, label) => {
  const info = await page.evaluate(() => {
    const doc = document.documentElement;
    return { scrollWidth: doc.scrollWidth, clientWidth: doc.clientWidth };
  });
  record(
    `${label}: zero page horizontal overflow`,
    info.scrollWidth <= info.clientWidth + 1,
    `scrollWidth=${info.scrollWidth} clientWidth=${info.clientWidth}`,
  );
};

const run = async () => {
  const pw = await loadPlaywright();
  const launchOpts = {
    headless: true,
    ignoreDefaultArgs: ["--hide-scrollbars"],
  };
  if (process.env.CHROMIUM_PATH) launchOpts.executablePath = process.env.CHROMIUM_PATH;
  const browser = await pw.chromium.launch(launchOpts);

  try {
    // =========================================================================
    // 1. DIFFUSION COMMAND BUILDER (2x Retina ink centering, line 9, tabs, flip)
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      for (const dark of [false, true]) {
        const mode = dark ? "dark" : "light";
        await gotoPage(page, "/cookbook/diffusion/MiniMax/MiniMax-H3", dark, ".sgd-ar-builder");
        await checkNoPageOverflow(page, `Diffusion MiniMax-H3 ${mode} 1440`);

        const vendorRows = await page.locator('.sgd-ar-builder [aria-label="Hardware Platform"] .sg-dep-row-label').allTextContents();
        record(
          `Diffusion MiniMax-H3 ${mode}: renders vendor-grouped Hardware Platform rows`,
          vendorRows.length >= 6 && vendorRows[0] === "BLACKWELL",
          `vendors=${vendorRows.join(",")}`,
        );

        const cmdHead = page.locator(".sgd-ar-builder .sg-cmd-head").first();
        await cmdHead.scrollIntoViewIfNeeded();
        await page.waitForTimeout(80);
        const cmdHeadBox = await cmdHead.boundingBox();
        record(
          `Diffusion MiniMax-H3 ${mode}: renders unified AR Command header with Copy, cURL, Env`,
          Boolean(cmdHeadBox && cmdHeadBox.height >= 30 && await page.locator(".sgd-ar-builder .sg-cmd-head-actions button").count() === 3),
          `headH=${cmdHeadBox ? cmdHeadBox.height.toFixed(1) : "none"}`,
        );

        // Verify cURL modal does not clip the generated request (P0-1)
        await page.locator(".sgd-ar-builder .sg-cmd-head-actions button", { hasText: "cURL" }).click();
        await page.waitForSelector(".sgd-ar-builder .sg-modal-box .sg-cmd-pre");
        await page.waitForTimeout(80);
        const curlClip = await page.evaluate(() => {
          const pre = document.querySelector(".sgd-ar-builder .sg-modal-box .sg-cmd-pre");
          const wrap = pre && pre.parentElement;
          if (!pre || !wrap) return null;
          return { hiddenPx: Math.max(0, Math.round(pre.scrollHeight - pre.clientHeight)), wrapH: Math.round(wrap.getBoundingClientRect().height) };
        });
        record(
          `Diffusion MiniMax-H3 ${mode}: cURL modal renders full request without clipping`,
          Boolean(curlClip && curlClip.hiddenPx <= 1 && curlClip.wrapH >= 150),
          JSON.stringify(curlClip),
        );
        await page.locator(".sgd-ar-builder .sg-modal-close-btn").click();
        await page.waitForTimeout(200);
        await saveShot(page.locator(".sgd-ar-builder").first(), `diffusion-builder-${mode}.png`);
      }

      // Live resize check on Diffusion layout
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(250);
      await checkNoPageOverflow(page, "Diffusion MiniMax-H3 dark live-resize 390");
      await ctx.close();
    }

    // =========================================================================
    // 2. DEPLOYMENT + BENCHMARK + REPRODUCE MODAL + LIVE RESIZE + MOBILE
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      await gotoPage(page, "/cookbook/autoregressive/Mistral/Mistral-Large-4", false, ".sg-bench-table");
      await checkNoPageOverflow(page, "Deployment Mistral-Large-4 light 1440");

      // Check ACCURACY block has compact non-overflow bottom spacing (fixes GSM8K whitespace)
      const accInfo = await page.evaluate(() => {
        const wraps = [...document.querySelectorAll(".sg-bench-scroll-wrap")];
        const accWrap = wraps.find((w) => w.textContent && w.textContent.includes("GSM8K"));
        if (!accWrap) return null;
        const scroll = accWrap.querySelector(".sg-bench-scroll");
        const block = accWrap.closest(".sg-bench-block") || accWrap.parentElement;
        const row = accWrap.querySelector("tbody tr:last-child td");
        const br = block.getBoundingClientRect();
        const rr = row ? row.getBoundingClientRect() : null;
        return {
          overflowX: accWrap.getAttribute("data-overflow-x"),
          scrollPadBottom: scroll ? parseFloat(getComputedStyle(scroll).paddingBottom) : null,
          belowRowGap: rr ? br.bottom - rr.bottom : null,
        };
      });
      record(
        "Deployment Benchmark ACCURACY: compact bottom spacing without phantom scrollbar pad",
        Boolean(accInfo && accInfo.overflowX !== "true" && accInfo.scrollPadBottom === 0 && accInfo.belowRowGap <= 26),
        JSON.stringify(accInfo),
      );
      await saveShot(page.locator("#deployment-configurator").first(), "deployment-mistral-light-1440.png");

      // Check Reproduce modal at short viewport (1280x500): sticky footer visible + scrollable body + contrast
      await page.setViewportSize({ width: 1280, height: 500 });
      await page.waitForTimeout(200);
      await page.getByRole("button", { name: /Reproduce/i }).first().click();
      await page.waitForSelector(".sg-modal-box", { timeout: 5000 });
      await page.waitForTimeout(150);
      const modalCheck = await page.evaluate(() => {
        const box = document.querySelector(".sg-modal-box");
        const head = box && box.querySelector(".sg-modal-head");
        const body = box && box.querySelector(".sg-modal-body");
        const foot = box && box.querySelector(".sg-modal-foot");
        const boxR = box.getBoundingClientRect();
        const headR = head && head.getBoundingClientRect();
        const footR = foot && foot.getBoundingClientRect();
        const helperCode = box.querySelector("code");
        const helperP = helperCode ? helperCode.parentElement : null;
        const opacity = helperP ? parseFloat(getComputedStyle(helperP).opacity) : 1;
        return {
          inViewport: boxR.top >= 0 && boxR.bottom <= window.innerHeight + 1,
          headVisible: Boolean(headR && headR.bottom <= window.innerHeight),
          footVisible: Boolean(footR && footR.bottom <= window.innerHeight + 1),
          bodyScrollable: Boolean(body && /auto|scroll/.test(getComputedStyle(body).overflowY)),
          helperOpacity: opacity,
        };
      });
      record(
        "Deployment Reproduce modal (1280x500): sticky header/footer in viewport, scrollable body, no opacity:0.7",
        Boolean(modalCheck.inViewport && modalCheck.headVisible && modalCheck.footVisible && modalCheck.bodyScrollable && modalCheck.helperOpacity >= 0.99),
        JSON.stringify(modalCheck),
      );
      await saveShot(page, "deployment-reproduce-modal-1280x500.png");
      await page.keyboard.press("Escape");
      await page.waitForTimeout(150);

      // Live resize 1440 -> 390 -> 1440 without reload: verify ResizeObserver updates data-overflow-x
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(300);
      const overflow390 = await page.evaluate(() => {
        const wraps = [...document.querySelectorAll(".sg-bench-scroll-wrap")];
        const speedWrap = wraps.find((w) => w.textContent && w.textContent.includes("TTFT"));
        return speedWrap ? speedWrap.getAttribute("data-overflow-x") : null;
      });
      record(
        "Deployment Benchmark live resize (1440->390): ResizeObserver enables data-overflow-x",
        overflow390 === "true",
        `data-overflow-x=${overflow390}`,
      );

      // Mobile 390x844 2x Retina: Python/Docker tab centering (insetY=6 skips parent border)
      const tabBtn = page.locator(".sg-command-visualizer-tab").first();
      await tabBtn.scrollIntoViewIfNeeded();
      const tabPng = await tabBtn.screenshot();
      if (SCREENSHOT_DIR) writeFileSync(join(SCREENSHOT_DIR, "deployment-mobile-tab.png"), tabPng);
      const tabInk = measureInkBounds(decodePng(tabPng), { insetX: 8, insetY: 6 });
      const tabDelta = tabInk ? Math.abs(tabInk.deltaPx) / 2 : 99;
      record(
        "Deployment Mobile 390: Python/Docker tab 2x Retina ink centered",
        tabDelta <= 1.0,
        `delta=${tabDelta.toFixed(2)}px CSS`,
      );
      await checkNoPageOverflow(page, "Deployment Mistral-Large-4 mobile 390");
      await saveShot(page.locator("#deployment-configurator").first(), "deployment-mistral-mobile-390.png");
      await ctx.close();
    }

    // =========================================================================
    // 3. PLAYGROUND (1280px squeeze, diff alignment, upward flip, focus ring, 24px font)
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      await gotoPage(page, "/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next", false, ".sg-pg-controls");
      await checkNoPageOverflow(page, "Playground Qwen3.8 light 1280 squeeze");

      // Check Playground Command card stacks at 1280px squeeze so <pre> has comfortable width (>= 400px)
      const squeezeCmd = await page.evaluate(() => {
        const pg = document.querySelector(".sg-pg-controls")?.closest(".sg-command-visualizer");
        const pre = pg && pg.querySelector(".sg-cmd-pre");
        const flow = pg && pg.querySelector(".sg-visualizer-flow");
        return {
          flowW: flow ? flow.getBoundingClientRect().width : 0,
          preW: pre ? pre.getBoundingClientRect().width : 0,
        };
      });
      record(
        "Playground 1280px squeeze: @container stacks command rail for wide <pre>",
        squeezeCmd.preW >= 400,
        `flowW=${squeezeCmd.flowW.toFixed(1)} preW=${squeezeCmd.preW.toFixed(1)}`,
      );
      await saveShot(page.locator(".sg-pg-controls").first().locator(".."), "playground-1280-squeeze.png");

      // Toggle a Playground choice so diff lines appear, then verify +/- lines match unchanged left X (<= 0.5px)
      const pgRoot = page.locator(".sg-pg-controls").first().locator("..");
      const toggleChoice = pgRoot.locator('.sg-pg-axis .sg-command-visualizer-choice[aria-pressed="false"]:not([aria-disabled="true"])').first();
      if ((await toggleChoice.count()) > 0) {
        await toggleChoice.click();
        await page.waitForTimeout(150);
        const diffAlign = await pgRoot.evaluate((el) => {
          const spans = [...el.querySelectorAll(".sg-cmd-diff-inner > span")];
          const added = spans.find((s) => s.textContent && s.textContent.startsWith("+ "));
          const unch = spans.find((s) => s.textContent && s.textContent.startsWith("  "));
          if (!added || !unch) return null;
          const ar = added.getBoundingClientRect();
          const ur = unch.getBoundingClientRect();
          const ap = parseFloat(getComputedStyle(added).paddingLeft);
          const up = parseFloat(getComputedStyle(unch).paddingLeft);
          const ab = parseFloat(getComputedStyle(added).borderLeftWidth);
          return {
            textDelta: Math.abs((ar.left + ab + ap) - (ur.left + up)),
            addedBorderLeft: ab,
            addedBoxShadow: getComputedStyle(added).boxShadow,
          };
        });
        if (diffAlign) {
          record(
            "Playground Diff: + / - lines align horizontally with unchanged lines (inset box-shadow)",
            diffAlign.textDelta <= 0.5 && diffAlign.addedBorderLeft === 0,
            JSON.stringify(diffAlign),
          );
        }
      }

      // Check Playground select upward flip near viewport bottom (1280x500)
      await page.setViewportSize({ width: 1280, height: 500 });
      await page.waitForTimeout(150);
      const pgSelect = pgRoot.locator(".sg-command-select").first();
      if ((await pgSelect.count()) > 0) {
        await pgSelect.evaluate((el) => {
          const r = el.getBoundingClientRect();
          window.scrollBy(0, r.top - (window.innerHeight - 90));
        });
        await page.waitForTimeout(120);
        await pgSelect.click();
        await page.waitForTimeout(120);
        const menuCheck = await page.evaluate(() => {
          const menu = document.querySelector(".sg-command-select-menu");
          if (!menu) return null;
          const mr = menu.getBoundingClientRect();
          return {
            placement: menu.getAttribute("data-placement"),
            top: mr.top,
            bottom: mr.bottom,
            inViewport: mr.top >= 0 && mr.bottom <= window.innerHeight + 1,
          };
        });
        record(
          "Playground Select near viewport bottom: flips upward inside viewport",
          Boolean(menuCheck && menuCheck.placement === "top" && menuCheck.inViewport),
          JSON.stringify(menuCheck),
        );
        await page.keyboard.press("Escape");
      }

      // Check root font-size: 24px (150% accessibility zoom) has zero overflow
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.evaluate(() => { document.documentElement.style.fontSize = "24px"; });
      await page.waitForTimeout(250);
      await checkNoPageOverflow(page, "Playground Qwen3.8 root-font-24px");
      await page.evaluate(() => { document.documentElement.style.fontSize = ""; });
      await ctx.close();
    }

    // =========================================================================
    // 4. COMMUNITY NOTES + 6-COL MARKDOWN TABLE (Light/Dark contrast, checkbox, mobile)
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      await gotoPage(page, "/cookbook/autoregressive/GLM/GLM-5.3-Flash", false, "#content-area");
      await checkNoPageOverflow(page, "GLM-5.3-Flash light 1440");

      // Check prose Markdown table header wrapping & Light-mode striping
      const mdTableCheck = await page.evaluate(() => {
        const tbl = document.querySelector(".prose table:not(.sg-bench-table):has(tr > :nth-child(6))");
        if (!tbl) return null;
        const th = tbl.querySelector("thead th");
        const csTbl = getComputedStyle(tbl);
        const csTh = th && getComputedStyle(th);
        const tr = tbl.getBoundingClientRect();
        const pr = tbl.parentElement.getBoundingClientRect();
        return {
          tableLayout: csTbl.tableLayout,
          thWhiteSpace: csTh && csTh.whiteSpace,
          thBg: csTh && csTh.backgroundColor,
          fitsParent: tr.width <= pr.width + 2 || getComputedStyle(tbl.parentElement).overflowX === "auto",
        };
      });
      record(
        "Markdown 6-col table (GLM-5.3-Flash Light 1440): auto layout, wrapped th, visible striping",
        Boolean(mdTableCheck && mdTableCheck.tableLayout === "auto" && mdTableCheck.thWhiteSpace === "normal" && mdTableCheck.fitsParent),
        JSON.stringify(mdTableCheck),
      );

      // Mobile 390: Markdown table zero page overflow on GLM-5.3-Flash
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(250);
      await checkNoPageOverflow(page, "GLM-5.3-Flash Light mobile 390");

      // Community Notes on Qwen4-35B-A3B: deterministic API mock so Light-mode <pre> contrast,
      // Apache-2.0 checkbox alignment, and mobile 390 author wrapping are verified reliably.
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.route("**/notes**", async (route) => {
        const url = route.request().url();
        if (url.includes("/me")) {
          return route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ login: "sglang-tester", canPost: true }),
          });
        }
        return route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            notes: [
              {
                id: "gate-note-1",
                title: "Verified FP8 serving command",
                body: "Use the following flag set for steady latency:\n```bash\nsglang serve --model-path Qwen/Qwen4-35B-A3B --tp 2\n```",
                tags: { hw: "H200", quant: "FP8" },
                sglangVersion: "0.5.16",
                createdAt: "2026-12-15T10:00:00Z",
                status: "approved",
                up: 4,
                down: 0,
                mine: null,
                author: { login: "very-long-community-contributor-handle", avatarUrl: "" },
              },
            ],
          }),
        });
      });
      await page.route("**/me", async (route) => route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ login: "sglang-tester", canPost: true }),
      }));
      await page.addInitScript(() => {
        try { window.localStorage.setItem("sglang-community-token", "gate-mock-token"); } catch {}
      });
      await gotoPage(page, "/cookbook/autoregressive/Qwen/Qwen4-35B-A3B", false, ".sg-community-notes");
      // Expand notes panel + switch to Whole page + open Share a note form + expand code note
      const toggleBtn = page.locator(".sg-community-notes button[aria-expanded]").first();
      if ((await toggleBtn.getAttribute("aria-expanded")) === "false") {
        await toggleBtn.scrollIntoViewIfNeeded();
        await toggleBtn.click();
        await page.waitForTimeout(150);
      }
      const wholePageBtn = page.locator(".sg-community-notes button").filter({ hasText: /Whole page/i }).first();
      if ((await wholePageBtn.count()) > 0) {
        await wholePageBtn.click();
        await page.waitForTimeout(150);
      }
      const shareBtn = page.locator(".sg-community-notes button").filter({ hasText: /Share a note/i }).first();
      if ((await shareBtn.count()) > 0) {
        await shareBtn.click();
        await page.waitForTimeout(150);
      }
      const moreBtn = page.locator(".sg-community-notes button").filter({ hasText: /Show more|Expand|Read more/i }).first();
      if ((await moreBtn.count()) > 0) {
        await moreBtn.click();
        await page.waitForTimeout(150);
      }
      const commCheck = await page.evaluate(() => {
        const commRoot = document.querySelector(".sg-community-notes");
        const pre = commRoot ? commRoot.querySelector("pre") : null;
        const preColor = pre ? getComputedStyle(pre).color : null;
        const preBg = pre ? getComputedStyle(pre).backgroundColor : null;
        const cbRow = commRoot ? commRoot.querySelector(".sg-checkbox-row") : null;
        const cb = cbRow ? cbRow.querySelector('input[type="checkbox"]') : null;
        const cbText = cb ? cb.nextElementSibling : null;
        const rowR = cbRow && cbRow.getBoundingClientRect();
        const cbR = cb && cb.getBoundingClientRect();
        const txR = cbText && cbText.getBoundingClientRect();
        return {
          hasNotProse: Boolean(commRoot && commRoot.classList.contains("not-prose")),
          hasPre: Boolean(pre),
          preColor,
          preBg,
          cbSlice: rowR && cbR && txR ? {
            cbX0: cbR.left - rowR.left,
            cbX1: cbR.right - rowR.left,
            txX0: txR.left - rowR.left,
            txX1: Math.min(rowR.width, txR.left - rowR.left + 120),
            lineH: parseFloat(getComputedStyle(cbText).lineHeight),
          } : null,
        };
      });
      const ratio = commCheck.hasPre ? contrastRatio(commCheck.preColor, commCheck.preBg) : 0;
      record(
        "Community Notes Light (Qwen4-35B-A3B): <pre> contrast >= 4.5:1 (not-prose isolated)",
        Boolean(commCheck.hasNotProse && commCheck.hasPre && ratio >= 4.5),
        `contrast=${ratio.toFixed(2)}:1 fg=${commCheck.preColor} bg=${commCheck.preBg}`,
      );
      // Measure true 2x Retina rendered-ink center of checkbox square vs first-line text cap ink (<= 0.75px CSS)
      let cbInkDeltaCss = 99;
      let cbInkDetail = "missing";
      if (commCheck.cbSlice) {
        const rowLoc = page.locator(".sg-community-notes .sg-checkbox-row").first();
        await rowLoc.scrollIntoViewIfNeeded();
        const rowBuf = await rowLoc.screenshot();
        if (SCREENSHOT_DIR) writeFileSync(join(SCREENSHOT_DIR, "community-checkbox-row-2x.png"), rowBuf);
        const rowPng = decodePng(rowBuf);
        const s = commCheck.cbSlice;
        const firstLineMaxY = Math.min(rowPng.height, Math.round(s.lineH * 2) + 4);
        const scanRange = (x0, x1, yMax) => {
          const { width, data } = rowPng;
          let minY = yMax;
          let maxY = -1;
          for (let y = 0; y < yMax; y += 1) {
            for (let x = Math.max(0, Math.floor(x0)); x < Math.min(width, Math.ceil(x1)); x += 1) {
              const i = (y * width + x) * 4;
              if (Math.max(255 - data[i], 255 - data[i + 1], 255 - data[i + 2]) > 45) {
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
              }
            }
          }
          return maxY >= minY ? { minY, maxY, mid: (minY + maxY) / 2 } : null;
        };
        const cbInk = scanRange(s.cbX0 * 2, s.cbX1 * 2, rowPng.height);
        const txInk = scanRange(s.txX0 * 2, s.txX1 * 2, firstLineMaxY);
        if (cbInk && txInk) {
          cbInkDeltaCss = Math.abs(cbInk.mid - txInk.mid) / 2;
          cbInkDetail = `delta=${cbInkDeltaCss.toFixed(2)}px CSS (cb=${cbInk.minY}..${cbInk.maxY} mid=${cbInk.mid.toFixed(1)}, line1=${txInk.minY}..${txInk.maxY} mid=${txInk.mid.toFixed(1)})`;
        }
      }
      record(
        "Community Notes Apache-2.0 checkbox: 2x Retina ink aligned with first line of text (<= 0.75px CSS)",
        cbInkDeltaCss <= 0.75,
        cbInkDetail,
      );
      // Verify Community Notes vote buttons ([thumbs-up 4] [thumbs-down 0]) are X and Y centered at 2x Retina
      for (const [label, sel] of [["up", 'button[aria-label^="Helpful"]'], ["down", 'button[aria-label^="Not helpful"]']]) {
        const vBtn = page.locator(`.sg-community-notes ${sel}`).first();
        if ((await vBtn.count()) > 0) {
          await vBtn.scrollIntoViewIfNeeded();
          const vBuf = await vBtn.screenshot();
          if (SCREENSHOT_DIR) writeFileSync(join(SCREENSHOT_DIR, `community-vote-${label}-2x.png`), vBuf);
          const vp = decodePng(vBuf);
          let minX = vp.width, maxX = -1, minY = vp.height, maxY = -1;
          for (let y = 6; y < vp.height - 6; y += 1) {
            for (let x = 6; x < vp.width - 6; x += 1) {
              const i = (y * vp.width + x) * 4;
              if (Math.max(255 - vp.data[i], 255 - vp.data[i + 1], 255 - vp.data[i + 2]) > 45) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
              }
            }
          }
          const dxCss = maxX >= minX ? Math.abs(((minX + maxX) / 2) - ((vp.width - 1) / 2)) / 2 : 99;
          const dyCss = maxY >= minY ? Math.abs(((minY + maxY) / 2) - ((vp.height - 1) / 2)) / 2 : 99;
          record(
            `Community Notes ${label} vote button: 2x Retina X and Y centered`,
            dxCss <= 1.0 && dyCss <= 1.25,
            `dx=${dxCss.toFixed(2)}px CSS dy=${dyCss.toFixed(2)}px CSS`,
          );
        }
      }
      if (SCREENSHOT_DIR && commCheck.hasNotProse) {
        const commEl = page.locator(".sg-community-notes").first();
        await saveShot(commEl, "community-notes-light-1440.png");
      }
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(250);
      await checkNoPageOverflow(page, "Qwen4-35B-A3B Community Notes mobile 390");
      if (SCREENSHOT_DIR) {
        await saveShot(page.locator(".sg-community-notes").first(), "community-notes-light-mobile-390.png");
      }
      await ctx.close();
    }

    // =========================================================================
    // 5. SPECBUNDLE + AGENTX + MAMBA CALCULATOR
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      await gotoPage(page, "/cookbook/specbundle/specbundle_usage", false, ".sg-specbundle");
      await checkNoPageOverflow(page, "SpecBundle light 1440");

      const sbCheck = await page.evaluate(() => {
        const sb = document.querySelector(".sg-specbundle");
        const copyBtn = sb && sb.querySelector(".sg-command-action-btn");
        const rows = [...(sb ? sb.querySelectorAll(".sg-specbundle-card") : [])];
        let maxInputLabelDelta = 0;
        for (const row of rows) {
          const label = row.querySelector("label.sg-specbundle-label");
          const input = row.querySelector('input:not([type="checkbox"]):not([type="radio"])');
          if (!label || !input) continue;
          const labelTarget = label.querySelector("span") || label;
          const lr = labelTarget.getBoundingClientRect();
          const ir = input.getBoundingClientRect();
          const labelTextCenter = (lr.top + lr.bottom) / 2;
          const inputCenter = (ir.top + ir.bottom) / 2;
          maxInputLabelDelta = Math.max(maxInputLabelDelta, Math.abs(labelTextCenter - inputCenter));
        }
        return { hasCopy: Boolean(copyBtn), maxInputLabelDelta };
      });
      record(
        "SpecBundle: Copy button present & input labels vertically centered against controls",
        Boolean(sbCheck.hasCopy && sbCheck.maxInputLabelDelta <= 2.5),
        JSON.stringify(sbCheck),
      );
      await saveShot(page.locator(".sg-specbundle").first(), "specbundle-light-1440.png");

      // AgentX + Mamba on Kimi-K3.1-Pro
      await gotoPage(page, "/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro", false, ".sg-agentx");
      await checkNoPageOverflow(page, "Kimi-K3.1-Pro AgentX+Mamba light 1440");
      const segBadge = page.locator(".sg-agentx button span").filter({ hasText: /^1$/ }).first();
      if ((await segBadge.count()) > 0) {
        await segBadge.scrollIntoViewIfNeeded();
        const segPng = await segBadge.screenshot();
        if (SCREENSHOT_DIR) writeFileSync(join(SCREENSHOT_DIR, "agentx-badge-1-light.png"), segPng);
        const segInk = measureInkBounds(decodePng(segPng), { insetX: 6, insetY: 6 });
        const segDelta = segInk ? Math.abs(segInk.deltaPx) / 2 : 99;
        record(
          "AgentX step badge [1]: 2x Retina ink centered without translateY hack",
          segDelta <= 1.0,
          `delta=${segDelta.toFixed(2)}px CSS`,
        );
      }
      await saveShot(page.locator(".sg-agentx").first(), "agentx-kimi-light-1440.png");
      if ((await page.locator(".sg-mamba-calc").count()) > 0) {
        await saveShot(page.locator(".sg-mamba-calc").first(), "mamba-calc-kimi-light-1440.png");
      }
      await ctx.close();
    }

    // =========================================================================
    // 5b. COMMAND ACTIONS + WARNING ICONS + AGENTX TABS AND DEPLOYMENT OPTIONS
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      for (const [route, scopes] of [
        ["/cookbook/autoregressive/GLM/GLM-5.3", ["#deployment-configurator", "[data-sg-playground]"]],
        ["/cookbook/diffusion/MiniMax/MiniMax-H3", [".sgd-ar-builder"]],
      ]) {
        for (const width of [1440, 1024, 390]) {
          await page.setViewportSize({ width, height: 900 });
          await gotoPage(page, route, false, `${scopes[scopes.length - 1]} .sg-cmd-head-actions button`);
          for (const scope of scopes) {
            const boxes = await page.locator(`${scope} .sg-cmd-head-actions`).first().locator("button").evaluateAll(
              (els) => els.map((el) => { const b = el.getBoundingClientRect(); return { top: b.top, width: b.width }; }),
            );
            record(
              `Command actions ${scope} at ${width}: Copy, cURL, and Env share one row and one width`,
              boxes.length === 3 && boxes.every((b) => Math.abs(b.top - boxes[0].top) <= 0.5 && Math.abs(b.width - boxes[0].width) <= 0.5),
              JSON.stringify(boxes),
            );
          }
        }
      }

      await page.setViewportSize({ width: 1440, height: 900 });
      for (const dark of [false, true]) {
        await gotoPage(page, "/cookbook/autoregressive/GLM/GLM-5.3", dark, '[data-callout-type="warning"]');
        const icon = await page.evaluate(() => {
          const host = document.querySelector('[data-callout-type="warning"] [data-component-part="callout-icon"]');
          const mark = host && getComputedStyle(host, "::before");
          const svg = host && host.querySelector("svg");
          return host && {
            mask: String(mark.maskImage || mark.webkitMaskImage).includes("data:image/svg"),
            tinted: mark.backgroundColor === getComputedStyle(host).color,
            original: svg ? getComputedStyle(svg).display : "none",
          };
        });
        record(
          `Warning callout ${dark ? "dark" : "light"}: shared triangle replaces the default icon`,
          Boolean(icon && icon.mask && icon.tinted && icon.original === "none"),
          JSON.stringify(icon),
        );
      }

      for (const width of [1440, 1024, 390]) {
        await page.setViewportSize({ width, height: 900 });
        await gotoPage(page, "/cookbook/autoregressive/GLM/GLM-5.3", false, ".sg-agentx-tabs");
        const tabs = await page.evaluate(() => {
          const bar = document.querySelector(".sg-agentx-tabs");
          const box = bar.getBoundingClientRect();
          const items = [...bar.querySelectorAll('[role="tab"]')].map((el) => el.getBoundingClientRect());
          const grid = document.querySelector(".sg-agentx-deploy-grid");
          return {
            scrolls: bar.scrollWidth > bar.clientWidth + 1,
            left: items[0].left - box.left,
            right: box.right - items[items.length - 1].right,
            gridOverflow: grid ? grid.scrollWidth - grid.clientWidth : 0,
          };
        });
        record(
          `AgentX tabs at ${width}: equal side insets, or a scrolling row when the tabs overflow`,
          (tabs.scrolls || Math.abs(tabs.left - tabs.right) <= 1.5) && tabs.gridOverflow <= 1,
          JSON.stringify(tabs),
        );
      }
      await ctx.close();
    }

    // =========================================================================
    // 6. MODEL DIRECTORY + POPULAR MODELS + DARK-MODE LOGOS + LEGACY MDX TABLES
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();

      // Directory: label alignment at 16px and 24px root font-size + mobile select descender clearance
      await gotoPage(page, "/cookbook/browse/by-modality", false, ".sgc-dir");
      await checkNoPageOverflow(page, "Model Directory light 1440");
      for (const rootFs of ["16px", "24px"]) {
        await page.evaluate((fs) => { document.documentElement.style.fontSize = fs; }, rootFs);
        await page.waitForTimeout(150);
        const dirAlign = await page.evaluate(() => {
          const rows = [...document.querySelectorAll(".sgc-dir-row")];
          let maxDelta = 0;
          for (const row of rows) {
            const label = row.querySelector(".sgc-dir-label");
            const firstPill = row.querySelector(".sgc-pill");
            if (!label || !firstPill) continue;
            const lr = label.getBoundingClientRect();
            const pr = firstPill.getBoundingClientRect();
            maxDelta = Math.max(maxDelta, Math.abs((lr.top + lr.bottom) / 2 - (pr.top + pr.bottom) / 2));
          }
          return maxDelta;
        });
        record(
          `Model Directory (root font-size ${rootFs}): .sgc-dir-label centered with first pill`,
          dirAlign <= 1.5,
          `maxDelta=${dirAlign.toFixed(2)}px`,
        );
      }
      await page.evaluate(() => { document.documentElement.style.fontSize = ""; });

      // Mobile 390 Directory select descender clearance
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(200);
      await checkNoPageOverflow(page, "Model Directory light mobile 390");
      const mobSel = await page.evaluate(() => {
        const el = document.querySelector(".sgc-dir-mobile-select");
        if (!el) return null;
        return { lineHeight: parseFloat(getComputedStyle(el).lineHeight), fontSize: parseFloat(getComputedStyle(el).fontSize) };
      });
      record(
        "Model Directory mobile select: line-height >= 1.2x font-size (no descender clip)",
        Boolean(mobSel && mobSel.lineHeight >= mobSel.fontSize * 1.2),
        JSON.stringify(mobSel),
      );

      // Section overviews: every provider mark loads, matches its theme, and has no backing slab
      await page.setViewportSize({ width: 1440, height: 900 });
      for (const section of ["autoregressive", "diffusion"]) {
        for (const isDark of [false, true]) {
          await gotoPage(page, `/cookbook/${section}/intro`, isDark, ".sgc-provider .sgc-mark");
          const otherTheme = isDark ? "-light." : "-dark.";
          await page.waitForFunction(
            (part) => !document.querySelector(`.sgc-provider .sgc-mark img[src*="${part}"]`), otherTheme, { timeout: 5000 },
          ).catch(() => {});
          const marks = await page.evaluate(async (part) => {
            const shown = [...document.querySelectorAll(".sgc-provider .sgc-mark img")];
            shown.forEach((img) => { img.loading = "eager"; });
            await Promise.all(shown.map((img) => img.decode().catch(() => {})));
            const isBare = (el) => ["rgba(0, 0, 0, 0)", "transparent"].includes(getComputedStyle(el).backgroundColor);
            return {
              tiles: document.querySelectorAll(".sgc-provider").length,
              withMark: shown.length + document.querySelectorAll(".sgc-provider .sgc-mark-initial").length,
              broken: shown.filter((img) => !img.naturalWidth).map((img) => img.src),
              wrongTheme: shown.filter((img) => img.src.includes(part)).map((img) => img.src),
              backed: shown.filter((img) => !isBare(img) || !isBare(img.parentElement)).map((img) => img.src),
              oversized: shown
                .filter((img) => img.getBoundingClientRect().height > 32.5 || img.getBoundingClientRect().width > 80.5)
                .map((img) => img.src),
            };
          }, otherTheme);
          record(
            `${section} overview ${isDark ? "Dark" : "Light"}: one themed, transparent mark per provider`,
            marks.tiles > 0 && marks.withMark === marks.tiles
              && !marks.broken.length && !marks.wrongTheme.length && !marks.backed.length && !marks.oversized.length,
            JSON.stringify(marks),
          );
          if (section === "autoregressive" && isDark) {
            await saveShot(page.locator("#content-area").first(), "intro-dark-logos.png");
          }
        }
      }

      // Provider view: opens in place, and Back returns to the shelf
      await gotoPage(page, "/cookbook/autoregressive/intro", false, ".sgc-provider");
      await page.locator(".sgc-provider", { hasText: "Google" }).click();
      const providerView = await page.evaluate(() => ({
        search: location.search,
        heading: document.activeElement?.textContent,
        vendors: [...new Set([...document.querySelectorAll(".sgc-model-card-vendor")].map((el) => el.textContent.trim()))],
        headImages: document.querySelectorAll(".sgc-provider-head img").length,
      }));
      await page.goBack();
      await page.waitForSelector(".sgc-provider-shelf", { timeout: 10000 }).catch(() => {});
      const shelfBack = await page.locator(".sgc-provider-shelf").count();
      record(
        "Provider view: filters by vendor, focuses its heading, and Back restores the shelf",
        providerView.search === "?provider=Google" && providerView.heading === "Google"
          && providerView.vendors.join() === "Google" && providerView.headImages === 0 && shelfBack === 1,
        JSON.stringify({ ...providerView, shelfBack }),
      );

      await page.locator(".sgc-provider", { hasText: "Google" }).click();
      await page.locator(".sgc-dir-back").press("Enter");
      await page.waitForFunction(() => document.activeElement?.classList.contains("sgc-provider"), null, { timeout: 5000 }).catch(() => {});
      const backFocus = await page.evaluate(() => ({ search: location.search, focused: document.activeElement?.textContent }));
      record(
        "Provider view: the All providers button clears the filter and focuses the provider tile",
        backFocus.search === "" && String(backFocus.focused).startsWith("Google"),
        JSON.stringify(backFocus),
      );

      // Provider order: every option lists the same providers, and Name is alphabetical
      const shelfNames = () => page.$$eval(".sgc-provider-name", (els) => els.map((el) => el.textContent.trim()));
      const orders = [];
      for (const option of ["Recently Updated", "Name", "Most Recipes"]) {
        await page.locator(".sgc-dir-sort button").first().click();
        await page.locator(".sgc-dir-sort-option", { hasText: new RegExp(`^${option}$`) }).click();
        orders.push(await shelfNames());
      }
      const byName = [...orders[1]].sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
      record(
        "Provider order: three orders over one provider set, with Name alphabetical",
        orders[1].length > 1 && orders[1].join() === byName.join()
          && orders.every((names) => [...names].sort().join() === [...orders[1]].sort().join())
          && orders[0].join() !== orders[1].join() && orders[2].join() !== orders[1].join(),
        JSON.stringify(orders.map((names) => names.slice(0, 4))),
      );

      // Long lists: every step shows more cards until all are visible, then Show fewer restores the first step
      const cardCount = () => page.locator(".sgc-model-card").count();
      const firstCount = await cardCount();
      const steps = [firstCount];
      for (let guard = 0; guard < 20; guard += 1) {
        const more = page.locator(".sgc-dir-expand button", { hasText: / more|remaining / }).first();
        if (!(await more.count())) break;
        await more.click();
        steps.push(await cardCount());
      }
      await page.locator(".sgc-dir-expand button", { hasText: "Show fewer" }).first().click();
      const collapsed = await cardCount();
      record(
        "Model Directory: Show more steps through the list and Show fewer returns to the first step",
        steps.length > 2 && steps.every((count, i) => i === 0 || count > steps[i - 1]) && collapsed === firstCount,
        JSON.stringify({ steps, collapsed }),
      );

      // Tag rows: one line per card, and the last chip ends inside the row
      const tagRows = await page.evaluate(() => [...document.querySelectorAll(".sgc-model-card-tags")].filter((row) => {
        const kids = [...row.children].map((el) => el.getBoundingClientRect());
        return kids.length && (kids[kids.length - 1].right > row.getBoundingClientRect().right + 0.6
          || kids.some((box) => Math.abs(box.top - kids[0].top) > 1));
      }).length);
      record("Model Directory: tag rows stay on one line inside the card", tagRows === 0, `overflowing=${tagRows}`);

      // Cookbook Overview (/cookbook/intro): PopularModels SVG chevrons + 320px & 24px font-scale zero overflow
      await gotoPage(page, "/cookbook/intro", true, 'button[aria-label="Previous model"]');
      const popCheck = await page.evaluate(() => {
        const prevBtn = document.querySelector('button[aria-label="Previous model"]');
        const nextBtn = document.querySelector('button[aria-label="Next model"]');
        return {
          hasSvgPrev: Boolean(prevBtn && prevBtn.querySelector("svg")),
          hasSvgNext: Boolean(nextBtn && nextBtn.querySelector("svg")),
        };
      });
      record(
        "PopularModels (/cookbook/intro): carousel chevrons render geometric SVG (not raw Unicode)",
        Boolean(popCheck.hasSvgPrev && popCheck.hasSvgNext),
        JSON.stringify(popCheck),
      );
      await saveShot(page.locator("#content-area").first(), "cookbook-intro-popular-dark.png");

      await page.setViewportSize({ width: 320, height: 568 });
      await page.waitForTimeout(200);
      await checkNoPageOverflow(page, "Cookbook Intro PopularModels Dark narrow mobile 320");
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.evaluate(() => { document.documentElement.style.fontSize = "24px"; });
      await page.waitForTimeout(200);
      await checkNoPageOverflow(page, "Cookbook Intro PopularModels Dark root-font-24px");
      await page.evaluate(() => { document.documentElement.style.fontSize = ""; });

      // Legacy inline-styled MDX tables (diffusion_model_benchmark.mdx) universally fixed in Light & Dark
      await page.setViewportSize({ width: 1440, height: 900 });
      for (const dark of [false, true]) {
        const mode = dark ? "dark" : "light";
        await gotoPage(page, "/cookbook/base/benchmarks/diffusion_model_benchmark", dark, ".prose table");
        const legTbl = await page.evaluate(() => {
          const tbl = document.querySelector(".prose table");
          const th = tbl && tbl.querySelector("thead th");
          const td1 = tbl && tbl.querySelector("tbody tr:nth-child(1) td");
          const td2 = tbl && tbl.querySelector("tbody tr:nth-child(2) td");
          return {
            tableLayout: tbl && getComputedStyle(tbl).tableLayout,
            thWhiteSpace: th && getComputedStyle(th).whiteSpace,
            row1Bg: td1 && getComputedStyle(td1).backgroundColor,
            row2Bg: td2 && getComputedStyle(td2).backgroundColor,
          };
        });
        record(
          `Legacy inline MDX tables (diffusion_model_benchmark ${mode}): universal auto layout, wrap th, theme zebra`,
          Boolean(
            legTbl.tableLayout === "auto"
            && legTbl.thWhiteSpace === "normal"
            && legTbl.row1Bg !== legTbl.row2Bg,
          ),
          JSON.stringify(legTbl),
        );
      }

      // =======================================================================
      // 9. ROUND-2 REGRESSION GATES (Zoom 1.5 modals, Markdown tables/scrollbars,
      //    Hunyuan mobile choice wrap, MiniMax-H3-Image Seed alignment, Home 320px,
      //    double-focus elimination, SpecBundle hover scope, #navbar flip clearance)
      // =======================================================================

      // Home page blog grid zero overflow at 320x568
      await page.setViewportSize({ width: 320, height: 568 });
      await gotoPage(page, "/", false, "a[href*='lmsys.org/blog']");
      await checkNoPageOverflow(page, "Home page blog grid narrow mobile 320");
      const blogFit = await page.evaluate(() => {
        const a = document.querySelector("a[href*='lmsys.org/blog']");
        const grid = a && a.parentElement;
        return grid ? { clientW: grid.clientWidth, scrollW: grid.scrollWidth } : null;
      });
      record(
        "Home page blog grid (320px): zero horizontal card overflow",
        Boolean(blogFit && blogFit.scrollW <= blogFit.clientW + 1),
        JSON.stringify(blogFit),
      );

      // GLM-5.3-Flash Markdown 6-col table: min-width: 0, uniform thead, visible scrollbar over Base-UI
      await page.setViewportSize({ width: 1440, height: 900 });
      await gotoPage(page, "/cookbook/autoregressive/GLM/GLM-5.3-Flash", false, ".prose table");
      const glmTbl = await page.evaluate(() => {
        const tables = [...document.querySelectorAll(".prose table")];
        const t = tables.find((el) => el.querySelectorAll("thead th").length >= 5) || tables[0];
        if (!t) return null;
        const headerCells = [...t.querySelectorAll("thead th")];
        const td = t.querySelector("tbody td");
        const scrollWrap = t.closest(".base-ui-disable-scrollbar");
        return {
          thBgUniform: headerCells.length >= 2 && getComputedStyle(headerCells[0]).backgroundColor === getComputedStyle(headerCells[1]).backgroundColor,
          tdMinW: td ? parseFloat(getComputedStyle(td).minWidth) : null,
          scrollBarWidth: scrollWrap ? getComputedStyle(scrollWrap).scrollbarWidth : "auto",
          fitsProse: t.getBoundingClientRect().width <= (t.closest(".prose")?.getBoundingClientRect().width || 9999) + 2,
        };
      });
      record(
        "Markdown 6-col table (GLM-5.3-Flash 1440): min-width:0, uniform thead, scrollbar over Base-UI",
        Boolean(glmTbl && glmTbl.thBgUniform && glmTbl.tdMinW === 0 && glmTbl.scrollBarWidth !== "none"),
        JSON.stringify(glmTbl),
      );

      // Deployment Reproduce modal stays inside viewport at CSS zoom 1.5
      await gotoPage(page, "/cookbook/autoregressive/Mistral/Mistral-Large-4", false, "#deployment-configurator");
      await page.evaluate(() => { document.documentElement.style.zoom = "1.5"; });
      await page.waitForTimeout(150);
      await page.getByRole("button", { name: /Reproduce/i }).first().click();
      await page.waitForSelector(".sg-modal-box", { timeout: 5000 });
      await page.waitForTimeout(150);
      const zoomModal = await page.evaluate(() => {
        const box = document.querySelector(".sg-modal-box");
        const head = box && box.querySelector(".sg-modal-head");
        const foot = box && box.querySelector(".sg-modal-foot");
        const br = box.getBoundingClientRect();
        const hr = head && head.getBoundingClientRect();
        const fr = foot && foot.getBoundingClientRect();
        return {
          innerH: window.innerHeight,
          top: br.top,
          bottom: br.bottom,
          headInVp: Boolean(hr && hr.top >= 0 && hr.bottom <= window.innerHeight),
          footInVp: Boolean(fr && fr.top >= 0 && fr.bottom <= window.innerHeight + 1),
        };
      });
      await page.keyboard.press("Escape");
      await page.evaluate(() => { document.documentElement.style.zoom = ""; });
      record(
        "Deployment Reproduce modal (CSS zoom 1.5): header & footer remain inside viewport",
        Boolean(zoomModal.headInVp && zoomModal.footInVp && zoomModal.top >= 0 && zoomModal.bottom <= zoomModal.innerH + 1),
        JSON.stringify(zoomModal),
      );

      // Diffusion HunyuanVideo-1.5 mobile choice zero text bleed + MiniMax-H3-Image Seed numeric input + Dark contrast
      await page.setViewportSize({ width: 390, height: 844 });
      await gotoPage(page, "/cookbook/diffusion/Tencent/HunyuanVideo-1.5", false, ".sgd-ar-builder");
      const choiceBleed = await page.evaluate(() => {
        let maxOverflow = 0;
        for (const btn of document.querySelectorAll(".sgd-ar-builder .sg-command-visualizer-choice")) {
          const ov = btn.scrollWidth - btn.clientWidth;
          if (ov > maxOverflow) maxOverflow = ov;
        }
        return { maxOverflow };
      });
      record(
        "Diffusion HunyuanVideo-1.5 Mobile 390: choices wrap with zero border bleed",
        choiceBleed.maxOverflow <= 1,
        JSON.stringify(choiceBleed),
      );

      await page.setViewportSize({ width: 1440, height: 900 });
      await gotoPage(page, "/cookbook/diffusion/MiniMax/MiniMax-H3-Image", true, ".sgd-ar-builder");
      const hwSelectedColor = await page.evaluate(() => {
        const el = document.querySelector('.sgd-ar-builder [aria-label="Hardware Platform"] [aria-checked="true"]');
        return el ? getComputedStyle(el).color : null;
      });
      record(
        "Diffusion Dark: selected hardware pill uses crisp #ffffff (>= 4.5:1 contrast)",
        hwSelectedColor === "rgb(255, 255, 255)",
        `color=${hwSelectedColor}`,
      );
      await page.locator('.sgd-ar-builder .sg-cmd-head-actions button', { hasText: "cURL" }).click();
      await page.waitForSelector(".sgd-ar-builder .sg-dep-wide-num-input");
      const seedAlign = await page.evaluate(() => {
        const inp = document.querySelector(".sgd-ar-builder .sg-dep-wide-num-input");
        const row = inp && inp.closest(".sg-dep-row");
        const label = row && row.querySelector(".sg-dep-row-label");
        if (!inp || !label) return null;
        return {
          width: Math.round(inp.getBoundingClientRect().width),
          deltaY: +Math.abs((label.getBoundingClientRect().top + label.getBoundingClientRect().height / 2) - (inp.getBoundingClientRect().top + inp.getBoundingClientRect().height / 2)).toFixed(2),
        };
      });
      record(
        "Diffusion MiniMax-H3-Image: Seed uses wide numeric input aligned with row label inside cURL modal",
        Boolean(seedAlign && seedAlign.width >= 116 && seedAlign.deltaY <= 3.0),
        JSON.stringify(seedAlign),
      );
      await page.locator(".sgd-ar-builder .sg-modal-close-btn").click();
      await page.waitForTimeout(180);

      // Directory mobile select upward flip clears sticky #navbar at 390x600
      await page.setViewportSize({ width: 390, height: 600 });
      await gotoPage(page, "/cookbook/browse/by-modality", false, ".sgc-dir-mobile-select");
      await page.evaluate(() => {
        const el = document.querySelector(".sgc-dir-mobile-select");
        if (el) window.scrollBy(0, el.getBoundingClientRect().top - 350);
      });
      await page.waitForTimeout(150);
      await page.locator(".sgc-dir-mobile-select").first().click();
      await page.waitForSelector(".sgc-dir-mobile-select-menu", { timeout: 5000 });
      await page.waitForTimeout(150);
      const navClear = await page.evaluate(() => {
        const nav = document.getElementById("navbar");
        const menu = document.querySelector(".sgc-dir-mobile-select-menu");
        if (!menu) return null;
        const navBot = nav ? nav.getBoundingClientRect().bottom : 0;
        const mr = menu.getBoundingClientRect();
        return { placement: menu.getAttribute("data-placement"), navBot, menuTop: mr.top, menuBot: mr.bottom, vh: window.innerHeight };
      });
      record(
        "Directory mobile select (390x600): upward flip clears sticky #navbar without overlap",
        Boolean(navClear && navClear.menuTop >= navClear.navBot - 1 && navClear.menuBot <= navClear.vh + 1),
        JSON.stringify(navClear),
      );

      // Mamba ratio calculator zero overflow at 1440 + root font-size 24px
      await page.setViewportSize({ width: 1440, height: 900 });
      await gotoPage(page, "/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro", false, ".sg-mamba-calc");
      await page.evaluate(() => { document.documentElement.style.fontSize = "24px"; });
      await page.waitForTimeout(200);
      const mamba24 = await page.evaluate(() => {
        const el = document.querySelector(".sg-mamba-calc");
        return el ? { clientW: el.clientWidth, scrollW: el.scrollWidth } : null;
      });
      await page.evaluate(() => { document.documentElement.style.fontSize = ""; });
      record(
        "Mamba Ratio Calculator (1440 + root font-size 24px): wrapping chips have zero overflow",
        Boolean(mamba24 && mamba24.scrollW <= mamba24.clientW + 1),
        JSON.stringify(mamba24),
      );

      // AgentX Copy / Copy all / Copy link uniform 2x Retina icon height & cap-height alignment
      await page.waitForSelector(".sg-agentx", { timeout: 10000 });
      const axIconChecks = [];
      for (const label of ["Copy", "Copy all", "Copy link"]) {
        const btn = page.locator(".sg-agentx button").filter({
          has: page.locator("span:not(:has(*))", { hasText: new RegExp(`^${label}$`) }),
        }).first();
        await btn.scrollIntoViewIfNeeded();
        await page.waitForTimeout(60);
        const png = decodePng(await btn.screenshot());
        const rectInfo = await btn.evaluate((el) => {
          const br = el.getBoundingClientRect();
          const svg = Array.from(el.querySelectorAll("svg")).find((s) => getComputedStyle(s).visibility !== "hidden" && s.getBoundingClientRect().width > 0);
          const span = Array.from(el.querySelectorAll("span")).find((s) => !s.children.length && s.textContent.trim() && getComputedStyle(s).visibility !== "hidden");
          if (!svg || !span) return null;
          const sr = svg.getBoundingClientRect();
          const tr = span.getBoundingClientRect();
          return {
            sx0: sr.left - br.left,
            sx1: sr.right - br.left,
            tx0: tr.left - br.left,
            capX1: Math.min(tr.right - br.left, tr.left - br.left + 8),
          };
        });
        if (!rectInfo) continue;
        const sInk = measureInkBounds(png, { xStart: Math.floor(rectInfo.sx0 * 2), xEnd: Math.ceil(rectInfo.sx1 * 2), insetY: 4 });
        const cInk = measureInkBounds(png, { xStart: Math.floor(rectInfo.tx0 * 2), xEnd: Math.ceil(rectInfo.capX1 * 2), insetY: 4 });
        if (sInk && cInk) {
          axIconChecks.push({
            label,
            iconH: +((sInk.maxY - sInk.minY + 1) / 2).toFixed(1),
            deltaCss: +(Math.abs(sInk.inkCenterY - cInk.inkCenterY) / 2).toFixed(2),
          });
        }
      }
      const axIconHeights = axIconChecks.map((x) => x.iconH);
      const axHeightSpread = axIconHeights.length === 3 ? +(Math.max(...axIconHeights) - Math.min(...axIconHeights)).toFixed(1) : 99;
      const axMaxDelta = axIconChecks.length === 3 ? Math.max(...axIconChecks.map((x) => x.deltaCss)) : 99;
      record(
        "AgentX Copy / Copy all / Copy link: uniform 2x Retina icon height and cap-height alignment",
        axIconChecks.length === 3 && axHeightSpread <= 1.0 && axMaxDelta <= 0.75,
        JSON.stringify({ spreadPx: axHeightSpread, maxDeltaCss: axMaxDelta, items: axIconChecks }),
      );

      // =======================================================================
      // 10. ROUND-3 BLUE-MIDLINE ALIGNMENT GATES (thumbs-up/down step, cmd-head
      //     height parity, stacked rails, zoom 1.5 bench non-clip, Diffusion
      //     status/expand/overlay fade, SpecBundle copy-fail/checkbox, AgentX focus)
      // =======================================================================

      // AgentX active tab outer focus ring & stacked KV rail
      const axFocusAndRail = await page.evaluate(() => {
        const tab = document.querySelector('.sg-agentx-tabs [role="tab"][aria-selected="true"]');
        if (tab) tab.focus();
        const kv = document.querySelector(".sg-agentx-row-kv");
        const kvPill = kv && kv.parentElement && kv.parentElement.querySelector(".sg-command-visualizer-choice");
        return {
          outlineOffset: tab ? getComputedStyle(tab).outlineOffset : null,
          kvDelta: kv && kvPill ? Math.abs(((kv.getBoundingClientRect().top + kv.getBoundingClientRect().bottom) / 2) - ((kvPill.getBoundingClientRect().top + kvPill.getBoundingClientRect().bottom) / 2)) : 0,
        };
      });
      record(
        "AgentX (Round-3): active tab outer focus ring (2px) & stacked KV rail centered",
        axFocusAndRail.outlineOffset === "2px" && axFocusAndRail.kvDelta <= 1.5,
        JSON.stringify(axFocusAndRail),
      );

      // Deployment Mistral-Large-4: cmd-head height parity, Benchmark zoom=1.5 non-clip, cURL modal 16px header
      await gotoPage(page, "/cookbook/autoregressive/Mistral/Mistral-Large-4", false, "#deployment-configurator");
      const depR3 = await page.evaluate(() => {
        const h = document.querySelector("#deployment-configurator .sg-cmd-head");
        const badge = h && h.querySelector(".sg-cmd-head-left > div:first-child");
        const tabs = h && h.querySelector('[role="tablist"]');
        const btn = h && h.querySelector(".sg-command-action-btn");
        const hs = [badge, tabs, btn].filter(Boolean).map((el) => el.getBoundingClientRect().height);
        const mids = [badge, tabs, btn].filter(Boolean).map((el) => {
          const q = el.getBoundingClientRect();
          return q.top + q.height / 2;
        });
        return {
          heights: hs.map((v) => +v.toFixed(1)),
          midSpread: hs.length === 3 ? +(Math.max(...mids) - Math.min(...mids)).toFixed(2) : 99,
        };
      });
      record(
        "Deployment cmd-head (Round-3): 22px Verified badge and 26px tabs and action buttons share one midline",
        depR3.heights.join() === "22,26,26" && depR3.midSpread <= 0.5,
        JSON.stringify(depR3),
      );

      await page.evaluate(() => { document.documentElement.style.zoom = "1.5"; });
      await page.waitForTimeout(150);
      const benchZoom15 = await page.evaluate(() => {
        const t = document.querySelector("#deployment-configurator .sg-bench-title");
        const r = document.querySelector("#deployment-configurator .sg-bench-repro");
        if (!t || !r) return null;
        const tr = t.getBoundingClientRect();
        const rr = r.getBoundingClientRect();
        const overlap = !(tr.right <= rr.left + 1 || tr.bottom <= rr.top + 1 || rr.bottom <= tr.top + 1);
        return { clipped: t.scrollWidth > t.clientWidth + 1, overlap };
      });
      await page.evaluate(() => { document.documentElement.style.zoom = ""; });
      record(
        "Deployment Benchmark header (Round-3, zoom 1.5): zero title clipping or Reproduce overlap",
        Boolean(benchZoom15 && !benchZoom15.clipped && !benchZoom15.overlap),
        JSON.stringify(benchZoom15),
      );

      // GLM-5.3-Flash stacked-choice left-rail centering
      await gotoPage(page, "/cookbook/autoregressive/GLM/GLM-5.3-Flash", false, "#deployment-configurator");
      const glmStackedRail = await page.evaluate(() => {
        const rows = [...document.querySelectorAll('#deployment-configurator .sg-dep-row:has(.sg-sel-choices[data-stacked="true"])')];
        const deltas = rows.map((row) => {
          const lbl = row.querySelector(".sg-dep-row-label");
          const pill = row.querySelector(".sg-command-visualizer-choice");
          const lr = lbl.getBoundingClientRect();
          const pr = pill.getBoundingClientRect();
          return Math.abs(((lr.top + lr.bottom) / 2) - ((pr.top + pr.bottom) / 2));
        });
        return { count: deltas.length, maxDelta: deltas.length ? +Math.max(...deltas).toFixed(2) : 99 };
      });
      record(
        "Deployment GLM-5.3-Flash (Round-3): stacked-choice left-rail labels centered against first pill row",
        glmStackedRail.count > 0 && glmStackedRail.maxDelta <= 1.5,
        JSON.stringify(glmStackedRail),
      );

      // Diffusion MiniMax-H3: AR-unified Copy stability, aligned Resources label, and clean Server Options disclosure
      await gotoPage(page, "/cookbook/diffusion/MiniMax/MiniMax-H3", false, ".sgd-ar-builder");
      const diffR3 = await page.evaluate(() => {
        const resRow = document.querySelector(".sgd-ar-builder .sg-dep-resources-body")?.closest(".sg-dep-row");
        const resLbl = resRow && resRow.querySelector(".sg-dep-row-label");
        const stepper = resRow && resRow.querySelector(".sg-dep-stepper");
        const lr = resLbl && resLbl.getBoundingClientRect();
        const sr = stepper && stepper.getBoundingClientRect();
        return {
          resDelta: lr && sr ? +Math.abs(((lr.top + lr.bottom) / 2) - ((sr.top + sr.bottom) / 2)).toFixed(2) : 99,
          discH: Math.round(document.querySelector(".sgd-ar-builder .sg-dep-disclosure-btn")?.getBoundingClientRect().height || 0),
        };
      });
      const copyBtn = page.locator(".sgd-ar-builder .sg-cmd-head-actions button").first();
      const copyW0 = (await copyBtn.boundingBox()).width;
      await copyBtn.click();
      await page.waitForTimeout(80);
      const copyW1 = (await copyBtn.boundingBox()).width;
      record(
        "Diffusion Builder (Round-3): Resources label aligned, 26px disclosure, Copy zero width jump",
        diffR3.resDelta <= 1.5 && diffR3.discH === 26 && Math.abs(copyW1 - copyW0) <= 0.5,
        JSON.stringify({ ...diffR3, copyDW: +(copyW1 - copyW0).toFixed(2) }),
      );

      // SpecBundle: universal .sg-checkbox-row and clipboard-failure warning state
      await gotoPage(page, "/cookbook/specbundle/specbundle_usage", false, ".sg-specbundle");
      const sbR3 = await page.evaluate(() => {
        const cbLbl = document.querySelector('.sg-specbundle label.sg-checkbox-row[for="sg-sb-trustRemoteCode"]');
        navigator.clipboard.writeText = () => Promise.reject(new Error("denied"));
        document.execCommand = () => false;
        return { hasCheckboxRow: Boolean(cbLbl) };
      });
      await page.locator(".sg-specbundle button.sg-command-action-btn").first().click();
      await page.waitForTimeout(80);
      const sbFailedAttr = await page.locator(".sg-specbundle button.sg-command-action-btn").first().getAttribute("data-copy-failed");
      record(
        "SpecBundle (Round-3): universal .sg-checkbox-row and Copy failure fallback state",
        sbR3.hasCheckboxRow && sbFailedAttr === "true",
        JSON.stringify({ ...sbR3, copyFailedAttr: sbFailedAttr }),
      );

      // =========================================================================
      // 11. ROUND-4 SITE-WIDE GATES (Copy page parity, Playground crash, descenders,
      //     Base-UI scrollbar display, raw tables, KaTeX, Home page, Gemma4 TOC, mobile prose)
      // =========================================================================
      // Home page: zero hydration/runtime errors, Copy page split height parity (34px), clean GitHub buttons, zero nested blog img buttons
      const homeErrors = [];
      const onHomeError = (err) => homeErrors.push(err.message);
      page.on("pageerror", onHomeError);
      await gotoPage(page, "/", false, "#content-area");
      const homeR4 = await page.evaluate(() => {
        const copyBtn = document.querySelector("#page-context-menu > #page-context-menu-button");
        const moreBtn = document.querySelector('#page-context-menu > button:not(#page-context-menu-button)');
        const cr = copyBtn && copyBtn.getBoundingClientRect();
        const mr = moreBtn && moreBtn.getBoundingClientRect();
        const ccs = copyBtn && getComputedStyle(copyBtn);
        const mcs = moreBtn && getComputedStyle(moreBtn);
        const copySvg = copyBtn && copyBtn.querySelector("svg");
        const moreSvg = moreBtn && moreBtn.querySelector("svg");
        const mid = (el) => {
          const r = el.getBoundingClientRect();
          return r.top + r.height / 2;
        };
        const iconMidDelta = copySvg && moreSvg ? +Math.abs(mid(copySvg) - mid(moreSvg)).toFixed(2) : 99;
        const ghBtns = [...document.querySelectorAll(".sg-home-gh-btn")];
        const ghSvgs = ghBtns.map((b) => {
          const svg = b.querySelector("svg");
          const p = svg && svg.querySelector("path");
          return {
            sw: svg ? svg.getAttribute("stroke-width") : null,
            hasPath: Boolean(p && (p.getAttribute("d") || "").length > 20),
          };
        });
        const popCarousel = document.querySelector('.sg-popular-models[role="region"]');
        const nestedBlogBtns = [...document.querySelectorAll("#content-area a button")].length;
        return {
          copyH: cr ? +cr.height.toFixed(1) : 0,
          moreH: mr ? +mr.height.toFixed(1) : 0,
          copyRadius: ccs ? ccs.borderTopLeftRadius : null,
          moreRadius: mcs ? mcs.borderTopRightRadius : null,
          iconMidDelta,
          ghBtns: ghBtns.length,
          ghSvgs,
          hasCarouselRegion: Boolean(popCarousel),
          nestedBlogBtns,
        };
      });
      page.off("pageerror", onHomeError);
      record(
        "Home & Global Chrome (Round-4/5): Copy page split parity, V5 GitHub buttons, carousel region, zero nested blog buttons",
        homeErrors.length === 0 &&
          Math.abs(homeR4.copyH - homeR4.moreH) <= 0.5 &&
          homeR4.copyRadius === homeR4.moreRadius &&
          homeR4.iconMidDelta <= 0.5 &&
          homeR4.ghBtns === 2 &&
          homeR4.ghSvgs.every((s) => s.sw === "1.15" && s.hasPath) &&
          homeR4.hasCarouselRegion &&
          homeR4.nestedBlogBtns === 0,
        JSON.stringify({ ...homeR4, pageErrors: homeErrors.length }),
      );

      // Qwen3.8-27B: Mamba code avoids descender clip on default TP1, and Intel XEON/BMG switch keeps Playground mounted
      await gotoPage(page, "/cookbook/autoregressive/Qwen/Qwen3.8-27B", false, ".sg-pg-controls");
      const mambaBefore = await page.evaluate(() => {
        const code = document.querySelector(".sg-mamba-calc code");
        const cs = code ? getComputedStyle(code) : null;
        return { mambaCodeH: code ? Math.round(code.getBoundingClientRect().height) : 0, mambaTrim: cs ? cs.textBoxTrim : null };
      });
      const xeonBtn = page.locator('#deployment-configurator [role="radio"]').filter({ hasText: /XEON/ }).first();
      await xeonBtn.click();
      await page.waitForTimeout(160);
      const pgAfterXeon = await page.evaluate(() => document.querySelectorAll(".sg-pg-controls").length);
      const bmgBtn = page.locator('#deployment-configurator [role="radio"]').filter({ hasText: /BMG/ }).first();
      await bmgBtn.click();
      await page.waitForTimeout(160);
      const pgAfterBmg = await page.evaluate(() => document.querySelectorAll(".sg-pg-controls").length);
      record(
        "Qwen3.8-27B (Round-4): Intel XEON/BMG switch preserves Playground & Mamba code avoids descender clip",
        pgAfterXeon === 1 && pgAfterBmg === 1 && mambaBefore.mambaCodeH >= 15 && mambaBefore.mambaTrim !== "trim-both",
        JSON.stringify({ pgAfterXeon, pgAfterBmg, ...mambaBefore }),
      );

      // SpecBundle Supported Models + Speculative Decoding KaTeX + Base-UI scrollbar display:block
      await gotoPage(page, "/cookbook/specbundle/supported_models", false, ".prose table");
      const sbTablesR4 = await page.evaluate(async () => {
        const pw = document.querySelector("#content-area .prose").getBoundingClientRect().width;
        const tbl = document.querySelector(".prose table");
        const tr = tbl && tbl.querySelector("tbody tr");
        const tofuEmojiCount = ([...document.querySelectorAll(".prose table a")]
          .filter((a) => (a.textContent || "").includes("\u{1F917}")).length);
        const hfLinks = [...document.querySelectorAll(".prose table a.sg-hf-link")];
        const nestedButtons = hfLinks.filter((a) => a.querySelector("button")).length;
        const beforeBg = hfLinks[0] ? getComputedStyle(hfLinks[0], "::before").backgroundImage : "";
        const svgResp = await fetch("/images/huggingface-logo.svg");
        return {
          pw: Math.round(pw),
          trW: tr ? Math.round(tr.getBoundingClientRect().width) : 0,
          trH: tr ? Math.round(tr.getBoundingClientRect().height) : 0,
          tofuEmojiCount,
          hfCount: hfLinks.length,
          nestedButtons,
          hasBeforeLogo: beforeBg.includes("huggingface-logo.svg"),
          svgStatus: svgResp.status,
        };
      });
      record(
        "SpecBundle Supported Models (Round-4): full-width compact tables, zero tofu emoji, official HF logos loaded",
        sbTablesR4.trW >= sbTablesR4.pw - 2 &&
          sbTablesR4.trH > 0 &&
          sbTablesR4.trH <= 52 &&
          sbTablesR4.tofuEmojiCount === 0 &&
          sbTablesR4.hfCount === 15 &&
          sbTablesR4.nestedButtons === 0 &&
          sbTablesR4.hasBeforeLogo &&
          sbTablesR4.svgStatus === 200,
        JSON.stringify(sbTablesR4),
      );

      await gotoPage(page, "/docs/advanced_features/speculative_decoding", false, "#content-area");
      const specDecR4 = await page.evaluate(() => {
        const katexErrs = document.querySelectorAll(".katex-error").length;
        const sb = document.querySelector(".code-block .base-ui-disable-scrollbar");
        const wkDisp = sb ? getComputedStyle(sb, "::-webkit-scrollbar").display : null;
        const sbWidth = sb ? getComputedStyle(sb).scrollbarWidth : null;
        const emFlags = [...document.querySelectorAll(".prose table td code")].filter((c) => /—[a-z]/.test(c.textContent || "")).length;
        return { katexErrs, wkDisp, sbWidth, emFlags };
      });
      record(
        "Advanced Features (Round-4): zero KaTeX errors, single Base-UI code scrollbar (native hidden), zero Smartypants --flag corruption",
        specDecR4.katexErrs === 0 && specDecR4.wkDisp === "none" && specDecR4.sbWidth === "none" && specDecR4.emFlags === 0,
        JSON.stringify(specDecR4),
      );

      // Gemma4 TOC anchors unhidden + msprobe Accordion JSON docs restored
      await gotoPage(page, "/cookbook/autoregressive/Google/Gemma4", false, "#content-area");
      const gemmaTocR4 = await page.evaluate(() => ({
        asr: Boolean(document.getElementById("asr")),
        fleur: Boolean(document.getElementById("fleur-en_us")),
        logits: Boolean(document.getElementById("5-3-logits-correctness-validation")),
      }));
      record(
        "Gemma4 (Round-4): misplaced </details> fixed so ASR, FLEUR, and Logits headings mount in DOM",
        gemmaTocR4.asr && gemmaTocR4.fleur && gemmaTocR4.logits,
        JSON.stringify(gemmaTocR4),
      );

      await gotoPage(page, "/docs/developer_guide/msprobe_debugging_guide", false, "#content-area");
      const msprobeR4 = await page.evaluate(() => {
        const txt = document.getElementById("content-area")?.innerText || "";
        return { hasL0: txt.includes("L0 dump.json"), hasL1: txt.includes("L1 dump.json") };
      });
      record(
        "msprobe Debugging Guide (Round-4): L0 and L1 dump.json Accordion blocks render",
        msprobeR4.hasL0 && msprobeR4.hasL1,
        JSON.stringify(msprobeR4),
      );

      // Deployment Agentic Long-Context link: single continuous underline across space, descender clearance, zero orphan arrow
      await page.setViewportSize({ width: 1440, height: 900 });
      await gotoPage(page, "/cookbook/autoregressive/GLM/GLM-5.3-Flash", true, "#deployment-configurator");
      const underlineR4 = await page.evaluate(() => {
        const btn = [...document.querySelectorAll("button")].find((el) =>
          (el.textContent || "").includes("Jump to the Agentic Long-Context"),
        );
        if (!btn) return { found: false };
        const outer = btn.children[0];
        const nowrap = outer && outer.querySelector("span");
        const svg = btn.querySelector("svg");
        const csOuter = getComputedStyle(outer);
        const underlinedSpanCount = [...btn.querySelectorAll("span")].filter(
          (sp) => getComputedStyle(sp).textDecorationLine.includes("underline"),
        ).length;
        const row = btn.closest("div");
        const origW = row.style.width;
        let orphanCount = 0;
        for (let w = 320; w >= 180; w -= 4) {
          row.style.width = `${w}px`;
          if (nowrap && svg && svg.getBoundingClientRect().top > nowrap.getBoundingClientRect().bottom - 2) {
            orphanCount += 1;
          }
        }
        row.style.width = origW;
        return {
          found: true,
          offsetPx: parseFloat(csOuter.textUnderlineOffset),
          skipInk: csOuter.textDecorationSkipInk,
          underlinedSpanCount,
          orphanCount,
        };
      });
      record(
        "Deployment Footer Link (Round-4): single unbroken underline, descender clearance, zero orphan arrow",
        underlineR4.found &&
          underlineR4.offsetPx >= 3.5 &&
          underlineR4.skipInk === "none" &&
          underlineR4.underlinedSpanCount === 1 &&
          underlineR4.orphanCount === 0,
        JSON.stringify(underlineR4),
      );

      // Mobile 320px zero horizontal page overflow across previously overflowing docs pages
      await page.setViewportSize({ width: 320, height: 800 });
      const mobOverflows = {};
      for (const route of [
        "/docs/hardware-platforms/cpu_server",
        "/docs/references/production_request_trace",
        "/docs/advanced_features/attention_backend",
        "/docs/advanced_features/lora",
        "/cookbook/autoregressive/MiniMax/MiniMax-M2",
      ]) {
        await gotoPage(page, route, false, "#content-area");
        mobOverflows[route] = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      }
      record(
        "Mobile 320px Prose Wrapping (Round-4): zero page overflow across cpu_server, req_trace, attention_backend, lora, MiniMax-M2",
        Object.values(mobOverflows).every((ov) => ov <= 0),
        JSON.stringify(mobOverflows),
      );

      // =========================================================================
      // 12. ROUND-5 CROSS-DOMAIN GATES (Server Arguments col width, zoom 1.5 TOC
      //     clearance, Diffusion heading wrap, SpecBundle table & mobile nowrap,
      //     Kimi-K3.1-Pro PD Unified/Decode & unique tabpanel ID, Mamba padding)
      // =========================================================================
      await page.setViewportSize({ width: 1440, height: 900 });
      await gotoPage(page, "/docs/advanced_features/server_arguments", false, ".prose table");
      const saR5 = await page.evaluate(() => {
        const firstCell = document.querySelector(".prose table tbody td:first-child");
        const emFlags = [...document.querySelectorAll(".prose table td code")].filter((c) => /—[a-z]/.test(c.textContent || "")).length;
        return { col0W: firstCell ? Math.round(firstCell.getBoundingClientRect().width) : 0, emFlags };
      });
      record(
        "Server Arguments (Round-5): desktop Col 0 >= 200px (zero mid-word wrap) and zero Smartypants flags",
        saR5.col0W >= 200 && saR5.emFlags === 0,
        JSON.stringify(saR5),
      );

      await gotoPage(page, "/docs/advanced_features/attention_backend", false, ".prose table");
      const statusIconsLight = await page.evaluate(() => {
        const ok = document.querySelector(".sg-st-ok");
        const no = document.querySelector(".sg-st-no");
        const warn = document.querySelector(".sg-st-warn");
        const rawEmojis = ([...document.querySelectorAll(".prose table td")]
          .filter((td) => /[✅❌🚧⚠]/.test(td.textContent || "")).length);
        const maskOk = ok ? getComputedStyle(ok, "::before").maskImage : "";
        return {
          okCount: document.querySelectorAll(".sg-st-ok").length,
          noCount: document.querySelectorAll(".sg-st-no").length,
          warnCount: document.querySelectorAll(".sg-st-warn").length,
          okW: ok ? Math.round(ok.getBoundingClientRect().width) : 0,
          okColor: ok ? getComputedStyle(ok).color : null,
          hasMask: maskOk.includes("data:image/svg+xml"),
          rawEmojis,
        };
      });
      await gotoPage(page, "/docs/advanced_features/attention_backend", true, ".prose table");
      const statusIconsDarkColor = await page.evaluate(() => {
        const ok = document.querySelector(".sg-st-ok");
        return ok ? getComputedStyle(ok).color : null;
      });
      record(
        "Support Matrix Status Icons (Round-5): custom theme-aware SVG icons render in Light/Dark with zero raw emoji",
        statusIconsLight.okCount > 50 &&
          statusIconsLight.noCount > 50 &&
          statusIconsLight.warnCount === 2 &&
          statusIconsLight.okW === 16 &&
          statusIconsLight.hasMask &&
          statusIconsLight.rawEmojis === 0 &&
          statusIconsLight.okColor !== statusIconsDarkColor,
        JSON.stringify({ ...statusIconsLight, darkOkColor: statusIconsDarkColor }),
      );
      await gotoPage(page, "/docs/advanced_features/attention_backend", false, ".prose table");
      await page.evaluate(() => {
        document.documentElement.style.zoom = "1.5";
      });
      await page.waitForTimeout(100);
      const attnZoomR5 = await page.evaluate(() => {
        const side = document.querySelector("#content-side-layout");
        const ca = document.querySelector("#content-area");
        const tocHidden = !side || getComputedStyle(side).display === "none";
        const caW = ca ? Math.round(ca.getBoundingClientRect().width) : 0;
        const overflowX = document.documentElement.scrollWidth - document.documentElement.clientWidth;
        document.documentElement.style.zoom = "";
        return { tocHidden, caW, overflowX };
      });
      record(
        "Attention Backend zoom 1.5 (Round-5): right TOC hides so main content expands without overflow",
        attnZoomR5.tocHidden && attnZoomR5.caW >= 600 && attnZoomR5.overflowX <= 0,
        JSON.stringify(attnZoomR5),
      );

      await gotoPage(page, "/cookbook/diffusion/MiniMax/MiniMax-H3", false, ".sgd-ar-builder");
      await page.evaluate(() => {
        document.documentElement.style.zoom = "1.5";
      });
      await page.waitForTimeout(100);
      const diffZoomR5 = await page.evaluate(() => {
        const side = document.querySelector("#content-side-layout");
        const ca = document.querySelector("#content-area");
        const tocHidden = !side || getComputedStyle(side).display === "none";
        const caW = ca ? Math.round(ca.getBoundingClientRect().width) : 0;
        const heading = document.querySelector(".sgd-ar-builder .sg-dep-row-label");
        const overflow = heading ? heading.scrollWidth - heading.clientWidth : 99;
        const navTablists = document.querySelectorAll('nav[role="tablist"]').length;
        document.documentElement.style.zoom = "";
        return { tocHidden, caW, overflow, navTablists };
      });
      record(
        "Diffusion Builder zoom 1.5 (Round-5): right TOC hides, wide main content, zero label clip and zero <nav role=tablist>",
        diffZoomR5.tocHidden && diffZoomR5.caW >= 600 && diffZoomR5.overflow <= 1 && diffZoomR5.navTablists === 0,
        JSON.stringify(diffZoomR5),
      );

      await gotoPage(page, "/cookbook/specbundle/supported_models", false, ".prose table");
      const sbAlignR5 = await page.evaluate(() => {
        const col2Xs = [...document.querySelectorAll(".prose table thead th:nth-child(2)")].map((th) => th.getBoundingClientRect().left);
        const drift = col2Xs.length >= 2 ? +(Math.max(...col2Xs) - Math.min(...col2Xs)).toFixed(2) : 99;
        return { tableCount: col2Xs.length, col2Drift: drift };
      });
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(100);
      const sbMobR5 = await page.evaluate(() => {
        const links = [...document.querySelectorAll(".prose a.sg-hf-link")];
        const maxH = Math.max(0, ...links.map((a) => a.getBoundingClientRect().height));
        const maxRects = Math.max(0, ...links.map((a) => a.getClientRects().length));
        return { count: links.length, maxH: +maxH.toFixed(1), maxRects };
      });
      record(
        "SpecBundle Supported Models (Round-5): 7 tables column-aligned (<=1px) and 390px single-line HF links",
        sbAlignR5.tableCount === 7 && sbAlignR5.col2Drift <= 1 && sbMobR5.count === 15 && sbMobR5.maxH <= 28 && sbMobR5.maxRects <= 1,
        JSON.stringify({ ...sbAlignR5, ...sbMobR5 }),
      );

      await page.setViewportSize({ width: 1280, height: 900 });
      await gotoPage(page, "/cookbook/autoregressive/Qwen/Qwen3.8-27B", false, ".sg-mamba-calc");
      const mambaPadR5 = await page.evaluate(() => {
        const code = document.querySelector(".sg-mamba-calc code");
        return { padTop: code ? parseFloat(getComputedStyle(code).paddingTop) : 0 };
      });
      record(
        "Qwen3.8-27B Mamba Calculator 1280px (Round-5): inline padding:0 overridden for scrollbar clearance",
        mambaPadR5.padTop >= 2.5,
        JSON.stringify(mambaPadR5),
      );

      await page.setViewportSize({ width: 1440, height: 900 });
      await gotoPage(page, "/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro", false, "#deployment-configurator");
      const kimiUnifiedR5 = await page.evaluate(() => {
        const panelIds = document.querySelectorAll("#deployment-configurator-pg-panel").length;
        const routerCards = [...document.querySelectorAll("#deployment-configurator .sg-command-card-header")]
          .filter((el) => /PD Router/i.test(el.textContent || "")).length;
        return { panelIds, routerCards };
      });
      const decodeRadio = page.locator('#deployment-configurator [role="radio"]').filter({ hasText: /^Decode$/ }).first();
      await decodeRadio.click();
      await page.waitForTimeout(160);
      const kimiDecodeR5 = await page.evaluate(() => {
        const panelIds = document.querySelectorAll("#deployment-configurator-pg-panel").length;
        const pg = document.querySelector("[data-sg-playground]");
        const panel = document.querySelector("#deployment-configurator-pg-panel");
        const preText = panel?.textContent || "";
        const highlightedDiffs = panel
          ? [...panel.querySelectorAll("span, div")].filter((e) => e.style.background || e.style.borderLeft).length
          : 99;
        const hasVerified = Boolean(pg && /\bVerified\b/.test(pg.innerText || ""));
        return {
          panelIds,
          hasPort30100: preText.includes("--port 30100"),
          highlightedDiffs,
          hasVerified,
        };
      });
      record(
        "Kimi-K3.1-Pro Playground PD (Round-5): unique tabpanel ID, Unified hides PD Router, Decode has --port 30100 with zero phantom diff",
        kimiUnifiedR5.panelIds === 1 &&
          kimiUnifiedR5.routerCards === 0 &&
          kimiDecodeR5.panelIds === 1 &&
          kimiDecodeR5.hasPort30100 &&
          kimiDecodeR5.highlightedDiffs === 0 &&
          kimiDecodeR5.hasVerified,
        JSON.stringify({ unified: kimiUnifiedR5, decode: kimiDecodeR5 }),
      );

      await gotoPage(page, "/cookbook/specbundle/specbundle_usage", false, ".sg-specbundle");
      const sbA11yR5 = await page.evaluate(() => {
        const cb = document.querySelector('.sg-specbundle label.sg-checkbox-row > input[type="checkbox"]');
        const rg = document.querySelector('.sg-specbundle [role="radiogroup"]');
        const lblId = rg ? rg.getAttribute("aria-labelledby") : null;
        const trimmedInputs = [...document.querySelectorAll('.sg-specbundle input:not([type="checkbox"]):not([type="radio"])')]
          .filter((el) => getComputedStyle(el).textBoxTrim === "trim-both").length;
        return {
          cbMarginTop: cb ? parseFloat(getComputedStyle(cb).marginTop) : 0,
          hasRadiogroupLabel: Boolean(lblId && document.getElementById(lblId)),
          trimmedInputs,
        };
      });
      record(
        "SpecBundle Usage (Round-5): checkbox optical margin, radiogroup label, and unclipped input descenders/commas",
        sbA11yR5.cbMarginTop >= 1.0 && sbA11yR5.cbMarginTop <= 1.6 && sbA11yR5.hasRadiogroupLabel && sbA11yR5.trimmedInputs === 0,
        JSON.stringify(sbA11yR5),
      );

      await page.setViewportSize({ width: 520, height: 900 });
      await gotoPage(page, "/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next", false, ".sg-pg-cmd-title");
      const pgStackTitleR5 = await page.evaluate(() => {
        const title = document.querySelector(".sg-pg-cmd-title");
        const span = title && title.querySelector("span");
        const card = title && title.closest(".sg-pg-cmd-card");
        const cmdHead = card && card.querySelector(".sg-cmd-head");
        const cs = title ? getComputedStyle(title) : null;
        return {
          jc: cs ? cs.justifyContent : null,
          minH: cs ? cs.minHeight : null,
          leftDelta: span && cmdHead ? +Math.abs(span.getBoundingClientRect().left - cmdHead.getBoundingClientRect().left).toFixed(2) : 99,
        };
      });
      record(
        "Playground Stacked Command Header (Round-5): left-aligned with card content and zero excess min-height",
        pgStackTitleR5.jc === "flex-start" && pgStackTitleR5.minH === "0px" && pgStackTitleR5.leftDelta <= 2,
        JSON.stringify(pgStackTitleR5),
      );

      await ctx.close();
    }
    // =========================================================================
    // TOUCH LAYOUT: compact model carousel, builder controls, dialogs, assistant
    // =========================================================================
    {
      const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
      const page = await ctx.newPage();
      // Pixels around the center of a control that resolve to the control.
      await page.addInitScript(() => {
        window.__hit = (el) => {
          const q = el.getBoundingClientRect();
          const cx = q.left + q.width / 2;
          const cy = q.top + q.height / 2;
          const own = (x, y) => {
            const at = document.elementFromPoint(x, y);
            return Boolean(at) && (at === el || el.contains(at));
          };
          const reach = (dx, dy) => {
            let n = 0;
            while (n < 40 && own(cx + dx * (n + 1), cy + dy * (n + 1))) n += 1;
            return n;
          };
          return { w: reach(-1, 0) + reach(1, 0) + 1, h: reach(0, -1) + reach(0, 1) + 1 };
        };
      });
      for (const route of ["/", "/cookbook/intro"]) {
        const isHero = route === "/";
        const cases = isHero
          ? [[390, 844, 210], [320, 568, 210], [844, 390, 165], [780, 844, 165], [820, 1180, 165], [1024, 1366, 165]]
          : [[390, 844, 175], [320, 568, 175], [844, 390, 110], [780, 844, 110], [820, 1180, 110]];
        for (const [width, height, maxHeight] of cases) {
          await page.setViewportSize({ width, height });
          await gotoPage(page, route, false, ".sg-popular-models");
          const m = await page.evaluate(async () => {
            const root = document.querySelector(".sg-popular-models");
            root.scrollIntoView({ block: "center", behavior: "instant" });
            const box = root.getBoundingClientRect();
            const prev = root.querySelector('[aria-label="Previous model"]');
            const next = root.querySelector('[aria-label="Next model"]');
            const dots = [...root.querySelectorAll('[aria-label^="Show "]')];
            const heights = new Set();
            let wrapped = 0;
            let rows = 0;
            for (const dot of dots) {
              dot.click();
              await new Promise((done) => setTimeout(done, 30));
              heights.add(Math.round(root.getBoundingClientRect().height));
            }
            for (const slide of root.querySelectorAll(".sg-pop-compact")) {
              const tags = [...slide.querySelectorAll(".sg-pop-tag")];
              rows = Math.max(rows, new Set(tags.map((t) => Math.round(t.getBoundingClientRect().top))).size);
              for (const el of [...tags, slide.querySelector(".sg-pop-title")]) {
                const lines = new Set();
                const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
                while (walker.nextNode()) {
                  const range = document.createRange();
                  range.selectNodeContents(walker.currentNode);
                  for (const q of range.getClientRects()) lines.add(Math.round(q.top));
                }
                if (lines.size > 1) wrapped += 1;
              }
            }
            const a = prev.getBoundingClientRect();
            const z = next.getBoundingClientRect();
            const first = dots[0].getBoundingClientRect();
            const last = dots[dots.length - 1].getBoundingClientRect();
            return {
              height: +box.height.toFixed(1),
              heights: heights.size,
              rows,
              wrapped,
              insetDelta: +Math.abs((a.left - box.left) - (box.right - z.right)).toFixed(2),
              dotGapDelta: +Math.abs((first.left - a.right) - (z.left - last.right)).toFixed(2),
              prevHit: window.__hit(prev),
              nextHit: window.__hit(next),
              dotHit: window.__hit(dots[4]),
              overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
            };
          });
          const minArrowW = width < 360 ? 36 : 40;
          record(
            `Model carousel ${route} ${width}x${height}: compact, equal slides, symmetric controls, touch targets`,
            m.height <= maxHeight && m.heights === 1 && m.rows <= 2 && m.wrapped === 0 && (width >= 1024 || m.insetDelta <= 1) && m.dotGapDelta <= 1 &&
              m.prevHit.h >= 43 && m.nextHit.h >= 43 && m.prevHit.w >= minArrowW && m.nextHit.w >= minArrowW && m.dotHit.h >= 43 && m.dotHit.w >= (width < 360 ? 19 : 23) && m.overflow <= 0,
            JSON.stringify(m),
          );
        }
      }

      await page.setViewportSize({ width: 390, height: 844 });
      await gotoPage(page, "/", false, ".card");
      const cards = await page.evaluate(() => [...document.querySelectorAll("#content-area .card")].map((card) => {
        card.scrollIntoView({ block: "center", behavior: "instant" });
        const q = card.getBoundingClientRect();
        const hit = document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2);
        const link = hit && hit.closest("a[href]");
        return { href: link && link.getAttribute("href"), links: card.closest("a") ? 1 : card.querySelectorAll("a").length };
      }));
      record("Home cards: a tap on the card body opens its one link", cards.length >= 4 && cards.every((c) => c.href && c.links === 1), JSON.stringify(cards));

      await gotoPage(page, "/cookbook/diffusion/MiniMax/MiniMax-H3", false, ".sg-dep-stepper");
      const builder = await page.evaluate(() => {
        const at = (el) => (el.scrollIntoView({ block: "center", behavior: "instant" }), window.__hit(el));
        const field = document.querySelector(".sg-dep-stepper-field");
        const stepper = field.querySelector(".sg-dep-stepper");
        const minus = stepper.querySelector("button:first-of-type");
        const input = stepper.querySelector("input");
        const plus = stepper.querySelector("button:last-of-type");
        const mid = (el) => {
          const q = el.getBoundingClientRect();
          return q.top + q.height / 2;
        };
        const face = (el) => getComputedStyle(el).fontFamily.split(",")[0];
        return {
          fieldBorder: getComputedStyle(field).borderTopWidth,
          inputSize: parseFloat(getComputedStyle(input).fontSize),
          midDelta: +Math.max(...[minus.querySelector("svg"), plus.querySelector("svg"), field.querySelector(".sg-dep-stepper-label")].map((el) => Math.abs(mid(el) - mid(input)))).toFixed(2),
          minusHit: at(minus),
          discHit: at(document.querySelector(".sg-dep-disclosure-btn")),
          copyHit: at(document.querySelector(".sgd-ar-builder .sg-cmd-head-actions button")),
          sameFace: face(document.querySelector(".sgd-ar-builder .sg-cmd-pre")) === face(document.querySelector(".code-block pre code")),
        };
      });
      record(
        "Diffusion builder on touch: frameless stepper field, 16px input, centered glyphs, 44px targets, shared code face",
        builder.fieldBorder === "0px" && builder.inputSize >= 16 && builder.midDelta <= 1.5 &&
          builder.minusHit.h >= 44 && builder.discHit.h >= 44 && builder.copyHit.h >= 43 && builder.sameFace,
        JSON.stringify(builder),
      );

      // The hosted sheet is absent from the preview, so this stub repeats its box: 85vh of a taller
      // viewport plus a 48px bleed inside a fixed wrapper.
      await page.setViewportSize({ width: 390, height: 640 });
      const sheet = await page.evaluate(() => {
        const host = document.createElement("div");
        Object.assign(host.style, {
          position: "fixed",
          inset: "0",
          display: "flex",
          alignItems: "flex-end",
          zIndex: "40",
        });
        const el = document.createElement("div");
        el.id = "chat-assistant-sheet";
        el.setAttribute("aria-hidden", "true");
        el.style.setProperty("--bleed", "3rem");
        Object.assign(el.style, {
          boxSizing: "border-box",
          width: "100%",
          height: "calc(717px + var(--bleed))",
          marginBottom: "calc(-1 * var(--bleed))",
        });
        host.appendChild(el);
        document.body.appendChild(host);
        const top = el.getBoundingClientRect().top;
        document.documentElement.style.setProperty("--sg-vv-bottom", "300px");
        const typing = el.getBoundingClientRect();
        document.documentElement.style.removeProperty("--sg-vv-bottom");
        host.remove();
        return { top, typingTop: typing.top, typingBottom: typing.bottom - 48 };
      });
      record(
        "Assistant sheet: header stays in the visible area with and without the keyboard inset",
        sheet.top === 12 && sheet.typingTop === 12 && sheet.typingBottom === 340,
        JSON.stringify(sheet),
      );
      await ctx.close();
    }
    // Printing: a crash closes the page, so this check stays last
    const printPage = await browser.newPage();
    await gotoPage(printPage, "/docs/advanced_features/hicache_design", false, "#pagination");
    const printed = await printPage.pdf().then((pdf) => pdf.length, (err) => String(err).slice(0, 120));
    record("Guide page prints", typeof printed === "number", `result=${printed}`);
  } finally {
    await browser.close();
  }

  const failed = results.filter((r) => !r.ok);
  console.log(`\nVisual Geometry Gate Summary: ${results.length - failed.length}/${results.length} passed, ${failed.length} failed.`);
  if (failed.length > 0) {
    process.exitCode = 1;
  }
};

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
