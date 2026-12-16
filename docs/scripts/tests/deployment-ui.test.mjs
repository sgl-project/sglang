import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../../", import.meta.url);
const deploymentSource = readFileSync(new URL("src/snippets/_deployment.jsx", root), "utf8");
const playgroundSource = readFileSync(new URL("src/snippets/_playground.jsx", root), "utf8");
const directorySource = readFileSync(new URL("src/snippets/_model_directory.jsx", root), "utf8");
const cssSource = readFileSync(new URL("custom.css", root), "utf8");

const extractFn = (source, startMarker, endMarker, returnExpr, argNames = []) => {
  const start = source.indexOf(startMarker);
  const end = source.indexOf(endMarker, start);
  assert.ok(start >= 0 && end > start, `Could not locate ${startMarker}`);
  return new Function(...argNames, `${source.slice(start, end)}\nreturn ${returnExpr}`);
};

const depMakeStyles = extractFn(
  deploymentSource,
  "  const makeStyles = (isDark) => ({",
  "\n  // ==== 3.",
  "makeStyles",
  ["verifyStatusOf"],
)((v) => (v === true ? "verified" : v || "unverified"));

const pgMakeStyles = extractFn(
  playgroundSource,
  "  const makeStyles = (isDark) => ({",
  "\n  // ==========================================================================\n  // 9.",
  "makeStyles",
)();

const depCurlHelpers = extractFn(
  deploymentSource,
  "  const parseCurlEndpoint =",
  "\n  const curlEndpointLabel =",
  "{ parseCurlEndpoint, describeCurlFooter }",
)();

const pgCurlHelpers = extractFn(
  playgroundSource,
  "  const parseCurlEndpoint =",
  "\n  const curlEndpointLabel =",
  "{ parseCurlEndpoint, describeCurlFooter }",
)();

const packSingleRowTags = extractFn(
  directorySource,
  "  const packSingleRowTags =",
  "\n  const renderGrid =",
  "packSingleRowTags",
)();

const nextPopoverState = extractFn(
  directorySource,
  "  const nextPopoverState =",
  "\n  const dispatchPopover =",
  "nextPopoverState",
)();

test("Deployment and Playground makeStyles enforce neutral dark palette, aligned mobile-safe pills, and equal-size modal actions", () => {
  const blueSlate = /#(111827|1f2937|374151|4b5563|6b7280|9ca3af)/i;
  for (const isDark of [false, true]) {
    const s = depMakeStyles(isDark);
    const pg = pgMakeStyles(isDark);

    assert.equal(s.card.padding, s.cardColumn.padding);
    assert.equal(s.card.flexWrap, "wrap");
    assert.equal(s.vendorRow.flexWrap, "wrap");
    assert.equal(s.vendorLabel.width, "108px");
    assert.equal(s.hwItemsRow.display, "flex");
    assert.equal(s.hwItemsRow.flexWrap, "wrap");
    assert.equal(s.hwItemsRow.flex, "1 1 220px");
    assert.equal(s.hwChoiceBase.flexDirection, "row");
    assert.equal(s.hwChoiceBase.flexWrap, "wrap");
    assert.equal(s.hwChoiceBase.maxWidth, "100%");
    assert.equal(s.stackedChoiceBase.flexDirection, "column");
    assert.equal(s.stackedChoiceBase.maxWidth, "100%");
    assert.equal(s.hwChoiceBase.background, undefined);
    assert.equal(s.hwChoiceBase.borderColor, undefined);
    assert.equal(s.hwChoiceBase.color, undefined);
    assert.equal(s.hwSubtitle.fontVariantNumeric, "tabular-nums");
    assert.equal(s.hwSubtitle.whiteSpace, "normal");
    assert.equal(s.hwSubtitle.overflowWrap, "anywhere");
    assert.equal(s.selectorRow.display, "flex");
    assert.equal(s.fixedChoicePill.display, "inline-flex");
    assert.equal(s.fixedChoicePill.maxWidth, "100%");
    assert.equal(s.fixedChoiceDot.borderRadius, "50%");
    assert.equal(s.benchCard.maxWidth, "100%");
    assert.equal(s.benchCard.boxSizing, "border-box");
    assert.equal(s.benchHeader.minWidth, 0);
    assert.equal(s.benchVersion.overflowWrap, "anywhere");
    assert.equal(s.benchHeaderRight.flexShrink, undefined);
    assert.equal(s.benchHeaderRight.minWidth, 0);
    assert.equal(s.benchHeaderRight.maxWidth, "100%");

    for (const styles of [s, pg]) {
      assert.equal(styles.iconButton.background, undefined);
      assert.equal(styles.iconButton.borderColor, undefined);
      assert.equal(styles.iconButton.color, undefined);
      assert.equal(styles.copyLabelStack.display, "inline-grid");
      assert.equal(styles.copyLabelItem.gridArea, "1 / 1");
      assert.equal(styles.runModeWrap.overflow, undefined);
      const singleTab = styles.runModeChip(true, 0, 1);
      const firstTab = styles.runModeChip(true, 0, 2);
      const lastTab = styles.runModeChip(true, 1, 2);
      const middleTab = styles.runModeChip(false, 1, 3);
      assert.notEqual(firstTab.background, styles.commandHeader.background);
      assert.notEqual(firstTab.background, styles.runModeWrap.background);
      assert.equal(singleTab.borderRadius, "5px");
      assert.equal(singleTab.borderRight, undefined);
      assert.equal(firstTab.borderRadius, "5px 0 0 5px");
      assert.ok(firstTab.borderRight);
      assert.equal(lastTab.borderRadius, "0 5px 5px 0");
      assert.equal(lastTab.borderRight, undefined);
      assert.equal(middleTab.borderRadius, "0");
      assert.equal(middleTab.background, undefined);
      assert.equal(middleTab.color, undefined);
      assert.equal(styles.modalCloseBtn.boxSizing, "border-box");
      assert.equal(styles.modalCloseBtn.borderWidth, "1px");
      assert.equal(styles.modalCloseBtn.borderStyle, "solid");
      assert.equal(styles.modalCloseBtn.borderColor, undefined);
      assert.equal(styles.modalFooterCode.background, undefined);
      assert.equal(styles.modalFooterCode.border, undefined);
      assert.equal(styles.modalFooterCode.padding, undefined);
      assert.equal(styles.formGrid.display, "grid");
      assert.equal(styles.modalActionGrid.gridAutoColumns, "1fr");
      assert.equal(styles.primaryBtn.border, "1px solid #C54E36");
      assert.equal(styles.modalActionBtn.padding, styles.primaryBtn.padding);
      assert.equal(styles.modalActionBtn.fontSize, styles.primaryBtn.fontSize);
    }

    assert.equal(pg.card.maxWidth, "100%");
    assert.equal(pg.card.boxSizing, "border-box");
    assert.equal(pg.compactRow.minWidth, 0);
    assert.equal(pg.axisTitle.maxWidth, "100%");
    assert.equal(pg.axisTitle.overflowWrap, "anywhere");
    assert.equal(pg.field.flexWrap, "wrap");
    assert.equal(pg.field.maxWidth, "100%");
    assert.equal(pg.field.minWidth, 0);
    assert.equal(pg.chip.background, undefined);
    assert.equal(pg.chip.borderColor, undefined);
    assert.equal(pg.chip.maxWidth, "100%");
    assert.equal(pg.select.background, undefined);
    assert.equal(pg.select.minWidth, "68px");
    assert.equal(pg.select.maxWidth, "100%");
    assert.equal(pg.select.boxSizing, "border-box");
    assert.equal(pg.mtpWarn.display, "flex");
    assert.equal(s.mtpWarn.display, "flex");
    assert.equal(pg.baseStrip.alignItems, "flex-start");
    assert.equal(pg.baseStripLabel.minHeight, "24px");
    assert.equal(pg.baseStripSummary.display, "inline-flex");
    assert.equal(pg.baseStripSummary.alignItems, "center");
    assert.equal(pg.baseStripTokens.display, "inline-flex");
    assert.equal(pg.primaryBtn.background, s.primaryBtn.background);

    assert.equal(s.commandFooter.background, s.commandHeader.background);
    assert.equal(s.commandFooter.borderTop, s.commandHeader.borderBottom);
    assert.equal(s.commandFooter.justifyContent, "space-between");
    assert.match(s.commandFooter.padding, /^\d+px\s+[1-9]\d*px$/);
    assert.equal(s.ratingGroup.overflow, undefined);
    assert.equal(s.ratingGroup.display, "inline-grid");
    assert.equal(s.ratingGroup.gridTemplateColumns, "minmax(48px, 1fr) 1px minmax(48px, 1fr)");
    assert.equal(s.modalHeader.alignItems, "center");
    assert.equal(pg.modalHeader.alignItems, "center");
    assert.equal(s.formLabel.alignItems, "baseline");
    assert.equal(pg.formLabel.alignItems, "baseline");
    assert.equal(s.mtpWarn.lineHeight, "1.65");
    assert.equal(pg.mtpWarn.lineHeight, "1.65");
    assert.equal(pg.axisNote.lineHeight, "1.65");

    const idleUp = s.ratingButton("up", false, false);
    const activeUp = s.ratingButton("up", true, false);
    const activeDown = s.ratingButton("down", true, false);
    const busyUp = s.ratingButton("up", false, true);

    assert.equal(idleUp.background, undefined);
    assert.equal(idleUp.color, undefined);
    assert.equal(idleUp.fontVariantNumeric, "tabular-nums");
    assert.equal(activeUp.background, s.badge("verified").background);
    assert.equal(activeUp.color, s.badge("verified").color);
    assert.notEqual(activeDown.background, activeUp.background);
    assert.notEqual(activeDown.color, activeUp.color);
    assert.equal(busyUp.cursor, "not-allowed");
    assert.equal(busyUp.opacity, 0.6);

    if (isDark) {
      for (const key of ["card", "cardColumn", "fixedChoicePill", "commandWrap", "commandHeader", "commandFooter", "ratingGroup", "runModeWrap", "benchCard", "benchBlock", "modalBox"]) {
        assert.doesNotMatch(JSON.stringify(s[key]), blueSlate, `Deployment dark style ${key} contains blue-slate hex`);
      }
      for (const key of ["card", "baseStrip", "baseStripSummary", "commandWrap", "commandHeader", "runModeWrap", "dialog"]) {
        assert.doesNotMatch(JSON.stringify(pg[key]), blueSlate, `Playground dark style ${key} contains blue-slate hex`);
      }
    }
  }
});

test("Deployment and Playground parse cURL endpoints and port sources accurately and use unified SVG controls", () => {
  for (const helpers of [depCurlHelpers, pgCurlHelpers]) {
    assert.equal(
      helpers.parseCurlEndpoint("curl http://localhost:30000/v1/systemone -d '{}'"),
      "POST /v1/systemone",
    );
    assert.equal(
      helpers.parseCurlEndpoint("curl -X POST 'http://127.0.0.1:8001/v1/chat/completions'"),
      "POST /v1/chat/completions",
    );
    assert.equal(
      helpers.parseCurlEndpoint("curl -F 'file=@a.png' http://localhost:30000/v1/images/edits"),
      "POST /v1/images/edits",
    );
    assert.equal(
      helpers.parseCurlEndpoint("curl http://localhost:30000/v1/models"),
      "GET /v1/models",
    );
    assert.equal(helpers.parseCurlEndpoint("echo hello"), "cURL");
  }

  assert.deepEqual(
    depCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/systemone",
      "curl http://localhost:30000/v1/systemone",
      null,
    ),
    { kind: "host-and-port", portVar: "CURL_PORT" },
  );
  assert.deepEqual(
    depCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:{{CURL_DECODE_PORT}}/v1/chat/completions",
      "curl http://localhost:30100/v1/chat/completions",
      null,
    ),
    { kind: "host-and-port", portVar: "CURL_DECODE_PORT" },
  );
  assert.deepEqual(
    depCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:8001/v1/chat/completions",
      "curl http://localhost:8001/v1/chat/completions",
      8000,
    ),
    { kind: "host-fixed", port: "8001" },
  );
  assert.deepEqual(
    depCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions",
      "curl http://localhost:8000/v1/chat/completions",
      8000,
    ),
    { kind: "host-routed", port: "8000" },
  );
  assert.deepEqual(
    pgCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions",
      "curl http://localhost:8000/v1/chat/completions",
      8000,
      true,
    ),
    { kind: "host-routed", port: "8000" },
  );
  assert.deepEqual(
    pgCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:8001/v1/chat/completions",
      "curl http://localhost:8001/v1/chat/completions",
      8000,
      true,
    ),
    { kind: "host-fixed", port: "8001" },
  );
  assert.deepEqual(
    pgCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:8001/v1/chat/completions",
      "curl http://localhost:8001/v1/chat/completions",
      null,
      false,
    ),
    { kind: "host-fixed", port: "8001" },
  );
  assert.deepEqual(
    pgCurlHelpers.describeCurlFooter(
      "curl http://{{CURL_HOST}}:{{CURL_DECODE_PORT}}/v1/chat/completions",
      "curl http://localhost:30100/v1/chat/completions",
      null,
      false,
    ),
    { kind: "host-and-port", portVar: "CURL_DECODE_PORT" },
  );

  const hwStart = deploymentSource.indexOf('<div style={s.title}>Hardware Platform</div>');
  const hwEnd = deploymentSource.indexOf("{visibleSelectorDims", hwStart);
  assert.ok(hwStart >= 0 && hwEnd > hwStart, "Could not locate Hardware Platform section");
  const hwBlock = deploymentSource.slice(hwStart, hwEnd);
  assert.match(hwBlock, /style=\{s\.hwItemsRow\}/);
  assert.doesNotMatch(hwBlock, /maxHwCols|pad-|width:\s*"92px"/);

  const selStart = deploymentSource.indexOf("{visibleSelectorDims.length > 0 && (");
  const selEnd = deploymentSource.indexOf('<div style={s.commandWrap}>', selStart);
  assert.ok(selStart >= 0 && selEnd > selStart, "Could not locate unified selector card JSX");
  const selBlock = deploymentSource.slice(selStart, selEnd);
  assert.match(selBlock, /s\.selectorRow/);
  assert.match(selBlock, /s\.fixedChoicePill/);
  assert.match(selBlock, /s\.fixedChoiceDot/);
  assert.doesNotMatch(selBlock, /fixedChoicePill[^>]*role="radio"/);

  const footerStart = deploymentSource.indexOf("{recipeId && rating && (");
  const footerEnd = deploymentSource.indexOf("</div>\n            )}", footerStart);
  assert.ok(footerStart >= 0 && footerEnd > footerStart, "Could not locate rating footer JSX");
  const footerBlock = deploymentSource.slice(footerStart, footerEnd);
  assert.match(footerBlock, /s\.commandFooter/);
  assert.match(footerBlock, /className="sg-recipe-rating-btn"/);
  assert.match(footerBlock, /renderUiIcon\("up"\)/);
  assert.match(footerBlock, /renderUiIcon\("down"\)/);
  assert.doesNotMatch(footerBlock, /👍|👎/);

  for (const src of [deploymentSource, playgroundSource]) {
    assert.match(src, /curlFooterInfo\.kind === "host-fixed"/);
    assert.match(src, /Open Env/);
    assert.match(src, /s\.modalActionGrid/);
    assert.match(src, /s\.formGrid/);
    assert.match(src, /renderCopyLabel\(copied\)/);
    assert.match(src, /<svg \{\.\.\.svgProps\} width="14" height="14" style=\{\{ display: "block" \}\}>/);
    assert.match(src, /s\.runModeChip\(activeRunMode === mode, index, runModes\.length\)/);
    assert.doesNotMatch(src, /runModeChipLast/);
    assert.doesNotMatch(src, /⧉|\$ cURL|⚙ Env/);
  }
  assert.equal((deploymentSource.match(/htmlFor=\{inputId\}/g) || []).length, 3);
  assert.equal((playgroundSource.match(/htmlFor=\{\x60sg-pg-env-/g) || []).length, 2);
  assert.match(deploymentSource, /initialTarget\.focus\(\)/);
  assert.match(deploymentSource, /\.sg-modal-close-btn/);
  assert.match(deploymentSource, /className="sg-sel-choices" data-stacked=\{stackRow && !isSingle \? "true" : undefined\}/);
  assert.match(deploymentSource, /className="sg-bench-head"/);
  assert.match(deploymentSource, /className="sg-modal-backdrop"/);
  assert.match(deploymentSource, /className="sg-modal-body"/);
  assert.match(playgroundSource, /className="not-prose sg-command-visualizer"/);
  assert.match(playgroundSource, /className="sg-pg-controls"/);
  assert.match(playgroundSource, /className="sg-pg-flag-sub"/);
  assert.match(playgroundSource, /className="sg-cmd-diff-inner"/);
  assert.match(playgroundSource, /baseTokens\.length > 0 \? baseTokens\.join\(" \/ "\)/);
  assert.match(playgroundSource, /type="checkbox" style=\{\{ marginTop: 2, flexShrink: 0 \}\}/);
  assert.match(playgroundSource, /className="sg-modal-box"/);
  assert.match(playgroundSource, /className="sg-command-select"/);
  assert.match(playgroundSource, /className="sg-command-visualizer-choice" aria-label=\{spec\.title\} aria-pressed=\{on\}/);
  assert.match(playgroundSource, /baseStripTokens/);
  assert.match(playgroundSource, /firstField\.focus\(\)/);
  assert.doesNotMatch(playgroundSource, /const baseSummary\b|join\(" \u00b7 "\)/);
});

test("ModelDirectory uses uniform zero-jump cards, adaptive single-row tag packing with reserve boundary, and clean UI copy", () => {
  const ocrTags = [
    { key: "t:vlm", label: "VLM" },
    { key: "t:mllm", label: "MLLM" },
    { key: "t:ocr", label: "OCR" },
    { key: "t:doc", label: "Document Parsing" },
  ];
  const ocrNarrow = packSingleRowTags(ocrTags, 186);
  assert.deepEqual(ocrNarrow.visible.map((x) => x.label), ["VLM", "MLLM", "OCR"]);
  assert.deepEqual(ocrNarrow.hidden.map((x) => x.label), ["Document Parsing"]);

  const ocrWide = packSingleRowTags(ocrTags, 280);
  assert.equal(ocrWide.visible.length, 4);
  assert.equal(ocrWide.hidden.length, 0);

  const ergoTags = [
    { key: "t:moe", label: "MoE" },
    { key: "t:reason", label: "Reasoning" },
    { key: "t:tool", label: "Tool Calling" },
  ];
  assert.equal(packSingleRowTags(ergoTags, 280).hidden.length, 0);

  const equalTags = [
    { key: "a", label: "AAAA" },
    { key: "b", label: "BBBB" },
    { key: "c", label: "CCCC" },
    { key: "d", label: "DDDD" },
  ];
  const reserveUnder = packSingleRowTags(equalTags, 167);
  assert.equal(reserveUnder.visible.length, 2);
  assert.equal(reserveUnder.hidden.length, 2);
  const reserveExact = packSingleRowTags(equalTags, 168);
  assert.equal(reserveExact.visible.length, 3);
  assert.equal(reserveExact.hidden.length, 1);

  const singleLong = packSingleRowTags(
    [
      { key: "t:long", label: "Very Long Capability Tag Label" },
      { key: "t:next", label: "OCR" },
    ],
    186,
  );
  assert.equal(singleLong.visible.length, 1);
  assert.equal(singleLong.hidden.length, 1);

  const k = "ocr:/cookbook/ocr/unlimited-ocr-2";
  const k2 = "ocr:/cookbook/ocr/paddleocr-vl";
  let ps = { open: null, dismissed: [], guard: null };
  ps = nextPopoverState(ps, { type: "enter", key: k, isExpanded: false, x: 652, y: 457 });
  assert.equal(ps.open, k);
  assert.deepEqual(ps.dismissed, []);
  ps = nextPopoverState(ps, { type: "escape", keys: [k], x: 652, y: 457 });
  assert.equal(ps.open, null);
  assert.deepEqual(ps.dismissed, [k]);
  assert.deepEqual(ps.guard, { keys: [k], x: 652, y: 457 });
  ps = nextPopoverState(ps, { type: "enter", key: k, isExpanded: false, x: 652, y: 457 });
  assert.equal(ps.open, null);
  assert.deepEqual(ps.dismissed, [k]);
  ps = nextPopoverState(ps, { type: "pointerMove", x: 10, y: 10 });
  assert.equal(ps.guard, null);
  ps = nextPopoverState(ps, { type: "leave", key: k, hasFocus: true });
  assert.deepEqual(ps.dismissed, [k]);
  ps = nextPopoverState(ps, { type: "enter", key: k, isExpanded: false, x: 652, y: 457 });
  assert.equal(ps.open, k);
  assert.deepEqual(ps.dismissed, []);
  ps = nextPopoverState(ps, { type: "toggle", key: k, isExpanded: false, x: 652, y: 457 });
  assert.equal(ps.open, null);
  assert.deepEqual(ps.dismissed, []);
  ps = nextPopoverState(ps, { type: "toggle", key: k, isExpanded: true, x: 652, y: 457 });
  assert.equal(ps.open, null);
  assert.deepEqual(ps.dismissed, [k]);
  assert.deepEqual(ps.guard, { keys: [k], x: 652, y: 457 });
  ps = nextPopoverState(ps, { type: "enter", key: k, isExpanded: false, x: 652, y: 457 });
  assert.equal(ps.open, null);
  assert.deepEqual(ps.dismissed, [k]);
  ps = nextPopoverState(ps, { type: "blur", key: k, hasFocus: false, isHovered: true });
  assert.deepEqual(ps.dismissed, [k]);
  ps = nextPopoverState(ps, { type: "blur", key: k, hasFocus: false, isHovered: false });
  assert.deepEqual(ps.dismissed, []);

  let mixed = { open: k2, dismissed: [], guard: null };
  mixed = nextPopoverState(mixed, { type: "escape", keys: [k, k2], x: 487, y: 455 });
  assert.equal(mixed.open, null);
  assert.deepEqual(mixed.dismissed, [k, k2]);
  assert.deepEqual(mixed.guard, { keys: [k, k2], x: 487, y: 455 });
  mixed = nextPopoverState(mixed, { type: "escape", keys: [k, k2], x: 487, y: 455 });
  assert.deepEqual(mixed.dismissed, [k, k2]);
  mixed = nextPopoverState(mixed, { type: "leave", key: k2, hasFocus: false });
  assert.deepEqual(mixed.dismissed, [k]);
  mixed = nextPopoverState(mixed, { type: "blur", key: k, hasFocus: false, isHovered: false });
  assert.deepEqual(mixed.dismissed, []);

  let timed = { open: k, dismissed: [k2], guard: null };
  assert.equal(nextPopoverState(timed, { type: "close", key: k2 }).open, k);
  assert.equal(nextPopoverState(timed, { type: "close", key: k }).open, null);
  assert.equal(nextPopoverState(timed, { type: "close" }).open, null);
  assert.equal(nextPopoverState({ open: k, dismissed: [], guard: null }, { type: "enter", key: k2, isExpanded: true, x: 100, y: 100 }).open, null);
  assert.equal(nextPopoverState({ open: k, dismissed: [], guard: null }, { type: "toggle", key: k2, isExpanded: false }).open, null);
  const reset = nextPopoverState({ open: k, dismissed: [k, k2], guard: { keys: [k], x: 1, y: 1 } }, { type: "reset" });
  assert.deepEqual(reset, { open: null, dismissed: [], guard: null });

  assert.doesNotMatch(directorySource, /sgc-model-grid--compact/);
  assert.match(directorySource, /ResizeObserver/);
  assert.match(directorySource, /className="sgc-dir-search-icon"/);
  assert.match(directorySource, /className="sgc-dir-clear-btn"/);
  assert.match(directorySource, /className="sgc-model-card-arrow"/);
  assert.match(directorySource, /className="sgc-tag-more-wrap"/);
  assert.match(directorySource, /data-card-key=\{cardKey\}/);
  assert.match(directorySource, /const onKey = \(e\) => \{\s*if \(e\.key !== "Escape" \|\| e\.isComposing\) return;\s*if \(e\.target instanceof Element && e\.target\.closest\("\.sgc-tag-more-wrap"\)\) return;\s*dismissActivePopovers\(null\);/);
  assert.match(directorySource, /window\.addEventListener\("keydown", onKey\)/);
  assert.match(directorySource, /window\.addEventListener\("mousemove", onMove/);
  assert.match(directorySource, /dispatchPopover\(\{ type: "close", key \}\)/);
  assert.match(directorySource, /dispatchPopover\(\{ type: "reset" \}\)/);
  assert.match(directorySource, /onMouseLeave=\{\(e\) => \{[\s\S]{0,260}schedulePopoverClose\(cardKey\);/);
  assert.match(directorySource, /const isHovered = e\.currentTarget\.matches\(":hover"\);\s*dispatchPopover\(\{ type: "blur", key: cardKey, hasFocus, isHovered \}\);/);
  assert.match(directorySource, /onKeyDown=\{\(e\) => \{\s*if \(e\.key === "Escape"\) \{\s*e\.preventDefault\(\);\s*dismissActivePopovers\(cardKey\);/);
  assert.match(directorySource, /className="sgc-tag-more-pop-wrap"/);
  assert.match(directorySource, /data-dismissed=\{dismissedPopovers\.includes\(cardKey\) \? "true" : undefined\}/);
  assert.match(directorySource, /tabIndex=\{dismissedPopovers\.includes\(cardKey\) \? -1 : undefined\}/);
  assert.match(directorySource, /trigger\.focus\(\)/);
  assert.match(directorySource, /aria-expanded=\{isExpanded \? "true" : "false"\}/);
  assert.match(directorySource, /className="sgc-dir-mobile-select"/);
  assert.match(directorySource, /roleModality === "action" \? "action-policies" : "world-models-and-simulation"/);
  assert.doesNotMatch(directorySource, / \u00b7 |\u2014|decoding modes\x3b some/);
});

test("custom.css enforces tonal hover, single-ring search, full-width popover corridor, centered +N, and smooth Assistant cap", () => {
  const legacyStart = cssSource.indexOf("/* Legacy command visualizer controls.");
  const legacyEnd = cssSource.indexOf("/* Premium responsive diffusion command builder.", legacyStart);
  assert.ok(legacyStart >= 0 && legacyEnd > legacyStart, "Could not locate legacy visualizer CSS section");
  const legacyCss = cssSource.slice(legacyStart, legacyEnd);

  assert.doesNotMatch(legacyCss, /translateY\(-1px\)|scale\(1\.015\)/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-visualizer-choice\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-visualizer-tab\s*\{[^}]*background-color:\s*transparent;/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-action-btn\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-action-btn\[data-copied="true"\]\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-recipe-rating-btn\s*\{[^}]*background-color:\s*transparent;[^}]*color:\s*inherit;/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-modal-close-btn\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-modal-close-btn:focus-visible\s*\{[^}]*outline:\s*none;[^}]*border-color:\s*#D45D44;/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-select\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-input:focus-visible/);
  assert.match(legacyCss, /:where\(\.sg-command-visualizer-tab, \.sg-recipe-rating-btn\):focus-visible\s*\{[^}]*z-index:\s*1;/);

  assert.match(cssSource, /:where\(#navbar, #sidebar-content, #navigation-items, #mobile-nav, #content-area, #content-side-layout, \.sg-command-visualizer, \.sgc-dir, \.sgc-recipe-tags\),\s*:where\(#navbar, #sidebar-content, #navigation-items, #mobile-nav, #content-area, #content-side-layout, \.sg-command-visualizer, \.sgc-dir\) :where\(button, select, option, input, textarea\)\s*\{[^}]*text-rendering:\s*geometricPrecision;[^}]*font-kerning:\s*normal;[^}]*font-feature-settings:\s*"kern" 1;[^}]*font-optical-sizing:\s*none;/);
  assert.match(cssSource, /:where\(pre, code, kbd, samp, \.katex, \.katex \*\)\s*\{[^}]*text-rendering:\s*auto;/);
  assert.match(cssSource, /body:has\(\.sg-modal-backdrop\) #navbar\s*\{[^}]*z-index:\s*1;/);
  assert.match(cssSource, /body:has\(\.sg-modal-backdrop\) #content-area\s*\{[^}]*position:\s*relative;[^}]*z-index:\s*60;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-sel-choices\[data-stacked="true"\]\s*\{[^}]*display:\s*grid !important;[^}]*grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\);/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-controls\s*\{[^}]*gap:\s*0 !important;[^}]*border:\s*1px solid #e5e5e5;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-modal-box:not\(dialog\),\s*\.sg-command-visualizer dialog\.sg-modal-box\[open\]\s*\{[^}]*max-height:\s*82dvh !important;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-cmd-diff-inner\s*\{[^}]*width:\s*max-content;[^}]*min-width:\s*100%;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sgc-dir-row > \.sgc-dir-pills\s*\{\s*display:\s*none;\s*\}[\s\S]*\.sgc-dir-mobile-select-wrap\s*\{[^}]*display:\s*block;[^}]*width:\s*100%;[\s\S]*\.sgc-dir-mobile-select\s*\{[^}]*display:\s*flex;[^}]*padding:\s*0 12px;/);
  assert.match(cssSource, /@media \(max-width: 640px\) and \(pointer: coarse\)\s*\{\s*\.sgc-dir-mobile-select\s*\{\s*min-height:\s*44px;\s*\}\s*\}/);
  assert.match(cssSource, /\.sgc-dir-options\s*\{[^}]*top:\s*calc\(100% \+ 4px\);[^}]*width:\s*100%;/);
  assert.match(cssSource, /\.sgd-builder-recipe\s*\{[^}]*align-items:\s*flex-start;/);
  assert.match(cssSource, /\.sgd-builder-select-menu\s*\{[^}]*top:\s*calc\(100% \+ 4px\);[^}]*width:\s*100%;/);
  assert.match(cssSource, /\.sgd-builder-messages\s*\{[^}]*display:\s*flex;[^}]*align-items:\s*flex-start;/);
  assert.match(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\) :not\(pre\) > code\s*\{[^}]*padding:\s*1px 4px;/);
  assert.match(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\) input\[type="checkbox"\]\s*\{[^}]*margin-top:\s*0 !important;/);
  assert.match(cssSource, /\.sgc-tag-more-wrap\[data-dismissed="true"\] \.sgc-tag-more-pop-wrap\s*\{\s*transition:\s*none;\s*\}/);
  assert.match(cssSource, /\.sg-modal-body\)/);
  assert.doesNotMatch(cssSource, /\.sgc-model-grid--compact/);
  assert.match(cssSource, /\.sgc-dir-search:focus-visible\s*\{[^}]*outline:\s*none;[^}]*box-shadow:/);
  assert.match(cssSource, /\.sgc-model-card-tags\s*\{[^}]*flex-wrap:\s*nowrap;/);
  assert.match(cssSource, /\.sgc-model-tag\s*\{[^}]*padding:\s*0 7px;[^}]*font-size:\s*11px;[^}]*line-height:\s*1;/);
  assert.match(cssSource, /\.sgc-model-tag:focus-visible\s*\{[^}]*outline:\s*none;[^}]*border-color:\s*#D45D44;/);
  assert.doesNotMatch(cssSource, /\.sgc-tag-more-btn:focus-visible\s*\{[^}]*outline:/);
  assert.match(cssSource, /\.sgc-model-item:has\([^{]+\)\s*\{[^}]*z-index:\s*20;/);
  assert.match(cssSource, /\.sgc-model-card-link\s*\{[^}]*z-index:\s*1;/);
  assert.match(cssSource, /\.sgc-tag-more-btn\s*\{[^}]*z-index:\s*16;[^}]*font-family:\s*inherit;[^}]*text-align:\s*center;/);
  assert.doesNotMatch(cssSource, /\.sgc-tag-more-btn\s*\{[^}]*padding:\s*0 7px;/);
  assert.match(cssSource, /\.sgc-tag-more-pop-wrap\s*\{[^}]*bottom:\s*calc\(100% - 8px\);[^}]*z-index:\s*15;[^}]*pointer-events:\s*none;/);
  assert.match(cssSource, /\.sgc-tag-more-wrap:not\(\[data-dismissed="true"\]\):is\(:hover, :focus-within, \[data-open="true"\]\) \.sgc-tag-more-pop-wrap\s*\{[^}]*opacity:\s*1;/);
  assert.match(cssSource, /\.sgc-tag-more-wrap:not\(\[data-dismissed="true"\]\):is\(:hover, :focus-within, \[data-open="true"\]\) \.sgc-tag-more-pop\s*\{[^}]*pointer-events:\s*auto;/);

  const darkDirStart = cssSource.indexOf("html.dark .sgc-dir-bar");
  const darkRecipeStart = cssSource.indexOf(":is(html.dark, [data-theme=\"dark\"]) .sgc-recipe-tags > span", darkDirStart);
  const darkDirEnd = cssSource.indexOf("/* Bold text", darkDirStart);
  assert.ok(darkDirStart >= 0 && darkRecipeStart > darkDirStart && darkDirEnd > darkRecipeStart, "Could not locate dark directory CSS section");
  const darkDirOnlyCss = cssSource.slice(darkDirStart, darkRecipeStart);
  const darkDirCss = cssSource.slice(darkDirStart, darkDirEnd);
  assert.doesNotMatch(darkDirOnlyCss, /148,\s*163,\s*184|rgb\(251,\s*146,\s*60\)/);
  assert.match(cssSource, /\.sgc-recipe-tags > :is\(a, span\)\s*\{[^}]*border-radius:\s*999px;/);
  assert.match(cssSource, /\.sgc-recipe-tags > a:hover\s*\{[^}]*border-color:\s*rgba\(55,\s*48,\s*163,\s*0\.30\);[^}]*text-decoration:\s*none;/);
  assert.doesNotMatch(cssSource, /\.sgc-recipe-tags > a[^{]*\{[^}]*text-decoration:\s*underline/);
  assert.match(darkDirCss, /:is\(html\.dark, \[data-theme="dark"\]\) \.sgc-recipe-tags > a:hover\s*\{[^}]*border-color:\s*rgba\(165,\s*180,\s*252,\s*0\.50\);[^}]*text-decoration:\s*none;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-menu\s*\{[^}]*top:\s*calc\(100% \+ 4px\);[^}]*width:\s*100%;/);
  assert.match(cssSource, /@media \(min-width: 641px\)\s*\{\s*\.sg-command-visualizer \.sg-command-select-value\s*\{\s*text-overflow:\s*clip;\s*\}\s*\}/);
  assert.doesNotMatch(deploymentSource, /<select\b/);
  assert.doesNotMatch(playgroundSource, /<select\b/);
  assert.doesNotMatch(directorySource, /<select\b/);
  assert.doesNotMatch(deploymentSource, />⚠️ |>ℹ️ /);
  assert.doesNotMatch(playgroundSource, /⚠️ /);
  assert.match(cssSource, /\.sg-agentx \.sg-agentx-win-actions\s*\{[^}]*grid-template-columns:\s*repeat\(3, minmax\(0, 1fr\)\);/);
  assert.match(cssSource, /\.sg-agentx \.sg-agentx-tabs\s*\{[^}]*flex-wrap:\s*nowrap !important;/);
  assert.match(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\) input\[type="checkbox"\]\s*\{[^}]*accent-color:\s*#D45D44;/);
  assert.match(cssSource, /\.sg-legacy-plate > div > div:nth-child\(2\)\s*\{[^}]*align-items:\s*stretch !important;/);
  assert.match(cssSource, /\.sg-legacy-plate label\s*\{[^}]*flex:\s*1 0 auto !important;[^}]*white-space:\s*nowrap;/);
  assert.match(cssSource, /\.sg-mamba-calc \.sg-mamba-grid\s*\{[^}]*grid-template-columns:\s*1fr !important;/);
  assert.match(cssSource, /\.sg-specbundle \.sg-specbundle-card\s*\{[^}]*flex-direction:\s*column !important;[^}]*align-items:\s*stretch !important;/);

  const agentxSource = readFileSync(new URL("src/snippets/_agentx.jsx", root), "utf8");
  const axStyles = agentxSource.slice(agentxSource.indexOf("// ==== 5. Styles ===="));
  assert.doesNotMatch(axStyles, /#1f2937|#111827|#374151|⧉|🔗|⚠️/);
  assert.match(axStyles, /className="not-prose sg-command-visualizer sg-agentx"/);
  assert.match(axStyles, /winBar:\s*\{[^}]*alignItems:\s*"flex-start"/);
  assert.match(axStyles, /segNum:\s*\(on\)\s*=>\s*\(\{[^}]*padding:\s*0/);
  assert.match(axStyles, /const cleanAgentxText = /);
  assert.match(axStyles, /className="sg-agentx-card"/);

  const legacyDir = new URL("src/snippets/autoregressive/", root);
  const legacyFiles = readdirSync(legacyDir).filter((f) => f.endsWith(".jsx"));
  assert.ok(legacyFiles.length >= 60);
  for (const file of legacyFiles) {
    const src = readFileSync(new URL(file, legacyDir), "utf8");
    assert.doesNotMatch(src, /#1f2937|#111827|#374151|#4b5563|#9ca3af/i, `${file} still contains blue-slate hex`);
    assert.match(src, /sg-command-visualizer sg-legacy-plate/, `${file} missing sg-legacy-plate class`);
  }

  const specbundleSource = readFileSync(new URL("src/snippets/specbundle/specbundle-deployment.jsx", root), "utf8");
  assert.doesNotMatch(specbundleSource, /#1f2937|#111827|#374151|#4b5563|#9ca3af/i);
  assert.match(specbundleSource, /sg-command-visualizer sg-specbundle/);

  for (const calcFile of [
    "src/snippets/_kimi_k3_mamba_ratio_calculator.jsx",
    "src/snippets/_kimi_k31_mamba_ratio_calculator.jsx",
    "src/snippets/_qwen38_mamba_ratio_calculator.jsx",
  ]) {
    const calcSource = readFileSync(new URL(calcFile, root), "utf8");
    assert.doesNotMatch(calcSource, /#1f2937|#111827|#374151|#64748b|#9ca3af|#f8fafc/i, `${calcFile} still contains blue-slate hex`);
    const calcJsx = calcSource.slice(calcSource.lastIndexOf("return ("));
    assert.doesNotMatch(calcJsx, / \u2014 | \u00b7 /);
    assert.match(calcSource, /sg-command-visualizer sg-mamba-calc/);
    assert.match(calcSource, /whiteSpace:\s*"pre"/);
  }

  assert.match(darkDirCss, /body:has\(#chat-assistant-sheet\[aria-hidden="false"\]\) #content-side-layout\s*\{[^}]*display:\s*none;/);
  assert.match(darkDirCss, /body:has\(#chat-assistant-sheet\[aria-hidden="false"\]\) #content-area\s*\{[^}]*width:\s*100%;/);
  assert.match(darkDirCss, /:has\(> #chat-assistant-sheet\[aria-hidden="false"\]\)\s*\{[^}]*clamp\(27\.5rem,\s*100vw - 62\.5rem,\s*36rem\)/);
});
