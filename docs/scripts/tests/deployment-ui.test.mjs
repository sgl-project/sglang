import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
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

const agentxSource = readFileSync(new URL("src/snippets/_agentx.jsx", root), "utf8");
const commandCards = { Deployment: deploymentSource, Playground: playgroundSource, AgentX: agentxSource };

const depStyles = extractFn(deploymentSource, "  const s = {", "\n  // ==== 3.", "s")();
const pgStyles = extractFn(
  playgroundSource,
  "  const s = {",
  "\n  // ==========================================================================\n  // 9.",
  "s",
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
  "\n  const nextVisibleLimit =",
  "packSingleRowTags",
)();

const nextVisibleLimit = extractFn(
  directorySource,
  "  const nextVisibleLimit =",
  "\n  const viewKey =",
  "nextVisibleLimit",
)();

const sortProviders = extractFn(
  directorySource,
  "  const sortProviders =",
  "\n  const sortOptions =",
  "sortProviders",
)();

const nextPopoverState = extractFn(
  directorySource,
  "  const nextPopoverState =",
  "\n  const dispatchPopover =",
  "nextPopoverState",
)();

test("Deployment and Playground styles use theme tokens, aligned mobile-safe pills, and equal-size modal actions", () => {
  const s = depStyles;
  const pg = pgStyles;

  assert.equal(s.card.padding, s.cardColumn.padding);
  assert.equal(s.card.flexWrap, "wrap");
  assert.equal(s.vendorRow.flexWrap, "wrap");
  assert.equal(s.vendorLabel.width, "var(--sg-label-col)");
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
  // Inter draws the tabular 1 with a slab serif, so single values keep proportional digits.
  assert.equal(s.hwSubtitle.fontVariantNumeric, undefined);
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
  assert.equal(pg.mtpWarn.display, "flex");
  assert.equal(s.mtpWarn.display, "flex");
  assert.equal(pg.baseStrip.alignItems, "flex-start");
  assert.equal(pg.baseStripLabel.minHeight, "24px");
  assert.equal(pg.baseStripSummary.display, "inline-flex");
  assert.equal(pg.baseStripSummary.alignItems, "center");
  assert.equal(pg.baseStripSummary.padding, "3px 8px");
  assert.equal(pg.baseStripSummary.minHeight, "26px");
  assert.equal(pg.baseStripTokens.display, "inline-flex");
  assert.equal(pg.primaryBtn.background, s.primaryBtn.background);

  assert.equal(s.commandFooter.background, s.commandHeader.background);
  assert.equal(s.commandFooter.borderTop, s.commandHeader.borderBottom);
  assert.equal(s.commandFooter.justifyContent, "space-between");
  assert.match(s.commandFooter.padding, /^\d+px\s+[1-9]\d*px$/);
  assert.equal(s.ratingGroup.overflow, undefined);
  assert.equal(s.ratingGroup.display, "inline-grid");
  assert.equal(s.ratingGroup.gridTemplateColumns, "minmax(50px, 1fr) 1px minmax(50px, 1fr)");
  assert.equal(s.modalHeader.alignItems, "center");
  assert.equal(pg.modalHeader.alignItems, "center");
  assert.equal(s.formLabel.alignItems, "center");
  assert.equal(pg.formLabel.alignItems, "center");
  assert.equal(s.mtpWarn.lineHeight, "18px");
  assert.equal(pg.mtpWarn.lineHeight, "18px");
  assert.equal(pg.axisNote.lineHeight, "18px");

  const idleUp = s.ratingButton("up", false, false);
  const activeUp = s.ratingButton("up", true, false);
  const activeDown = s.ratingButton("down", true, false);
  const busyUp = s.ratingButton("up", false, true);

  assert.equal(idleUp.background, undefined);
  assert.equal(idleUp.color, undefined);
  assert.equal(idleUp.fontVariantNumeric, undefined);
  assert.equal(activeUp.background, "var(--sg-ok-bg)");
  assert.equal(activeUp.color, "var(--sg-ok-ink)");
  assert.notEqual(activeDown.background, activeUp.background);
  assert.notEqual(activeDown.color, activeUp.color);
  assert.equal(busyUp.cursor, "not-allowed");
  assert.equal(busyUp.opacity, 0.6);

  // Brand red, white on red, and the two diff bars are the same in both themes. Every other color is a token.
  for (const [name, styles] of [["Deployment", s], ["Playground", pg]]) {
    const hexes = JSON.stringify(styles).match(/#[0-9a-f]{3,8}\b/gi) || [];
    assert.deepEqual([...new Set(hexes.map((hex) => hex.toLowerCase()))].filter((hex) => !["#c54e36", "#ffffff", "#10b981", "#ef4444"].includes(hex)), [], `${name} styles use a fixed color`);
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

  const ascendTemplate = "curl http://{{CURL_HOST}}:{{ASCEND_1214_PORT}}/v1/chat/completions";
  for (const describe of [depCurlHelpers.describeCurlFooter, pgCurlHelpers.describeCurlFooter]) {
    assert.deepEqual(
      describe(ascendTemplate, "curl http://localhost:8001/v1/chat/completions", null, false),
      { kind: "host-and-port", portVar: "ASCEND_1214_PORT" },
    );
  }
  assert.deepEqual(
    pgCurlHelpers.describeCurlFooter(
      ascendTemplate, "curl http://localhost:8000/v1/chat/completions", 8000, true),
    { kind: "host-routed", port: "8000" },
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

  const footerStart = deploymentSource.indexOf("{recipeId && ratingAvailable && (");
  const footerEnd = deploymentSource.indexOf("</div>\n            )}", footerStart);
  assert.ok(footerStart >= 0 && footerEnd > footerStart, "Could not locate rating footer JSX");
  const footerBlock = deploymentSource.slice(footerStart, footerEnd);
  assert.match(footerBlock, /s\.commandFooter/);
  assert.match(footerBlock, /className="sg-recipe-rating-btn"/);
  assert.match(footerBlock, /renderUiIcon\("up",\s*14\)/);
  assert.match(footerBlock, /renderUiIcon\("down",\s*14\)/);
  assert.doesNotMatch(footerBlock, /👍|👎/);
  assert.match(deploymentSource, /const \[ratings, setRatings\] = useState\(\{/);
  assert.match(deploymentSource, /const ratingRevRef = useRef\(\{\}\);/);
  assert.match(deploymentSource, /window\.addEventListener\("sglang-deploy-request-selection"/);
  assert.match(deploymentSource, /className="sg-bench-table"/);
  assert.match(deploymentSource, /fixedChoicePill:\s*\{[\s\S]*?padding:\s*"5px 10px"/);
  assert.match(deploymentSource, /"in-progress":\s*"Verifying"/);
  assert.match(deploymentSource, /trigger\.focus\(\{\s*preventScroll:\s*true\s*\}\)/);
  assert.match(playgroundSource, /trigger\.focus\(\{\s*preventScroll:\s*true\s*\}\)/);
  assert.match(playgroundSource, /className="sg-pg-cmd-footer"/);
  assert.match(playgroundSource, /sglang-deploy-request-selection/);
  assert.match(playgroundSource, /const verifiedSibling = matchedStatus === "verified"/);
  assert.doesNotMatch(playgroundSource, /window\.location\.hash\s*=/);
  assert.match(cssSource, /\.sgc-dir-status-bar\s*\{[^}]*min-height:\s*28px;/);
  assert.doesNotMatch(cssSource, /\.sg-legacy-plate\b/);
  assert.doesNotMatch(cssSource, /\.sgd-builder-choice\[data-soft="true"\]\[data-selected="true"\]::after/);

  for (const src of [deploymentSource, playgroundSource]) {
    assert.match(src, /curlFooterInfo\.kind === "host-fixed"/);
    assert.match(src, /Open Env/);
    assert.match(src, /s\.modalActionGrid/);
    assert.match(src, /s\.formGrid/);
    assert.match(src, /renderCopyLabel\(copied\)/);
    assert.match(src, /strokeWidth: Number\(\(\(1\.25 \* box\) \/ dim\)\.toFixed\(3\)\)/);
    assert.match(src, /s\.runModeChip\(activeRunMode === mode, index, runModes\.length\)/);
    assert.doesNotMatch(src, /runModeChipLast/);
    assert.doesNotMatch(src, /⧉|\$ cURL|⚙ Env/);
  }
  assert.equal((deploymentSource.match(/htmlFor=\{inputId\}/g) || []).length, 5);
  assert.equal((playgroundSource.match(/htmlFor=\{\x60sg-pg-env-/g) || []).length, 2);
  assert.match(deploymentSource, /initialTarget\.focus\(\{ preventScroll: true \}\)/);
  assert.match(deploymentSource, /const initialTarget = isCoarsePointer\(\) \|\| modal !== "env"/);
  assert.match(deploymentSource, /\.sg-modal-close-btn/);
  assert.match(deploymentSource, /className="sg-sel-choices"[\s\S]{0,160}role=\{isSingle \? undefined : "radiogroup"\}[\s\S]{0,160}data-stacked=\{stackRow && !isSingle \? "true" : undefined\}/);
  assert.match(deploymentSource, /className="sg-bench-head"/);
  assert.match(deploymentSource, /className="sg-modal-backdrop"/);
  assert.match(deploymentSource, /className="sg-modal-body"/);
  assert.match(playgroundSource, /className="not-prose sg-command-visualizer"/);
  assert.match(playgroundSource, /className="sg-pg-controls"/);
  assert.match(playgroundSource, /className="sg-pg-flag-sub"/);
  assert.match(playgroundSource, /className="sg-cmd-diff-inner"/);
  assert.match(playgroundSource, /baseTokens\.length > 0 \? baseTokens\.join\(" \/ "\)/);
  assert.match(playgroundSource, /className="sg-checkbox-row"/);
  assert.doesNotMatch(playgroundSource, /type="checkbox" style=\{\{ marginTop: 2/);
  assert.match(playgroundSource, /className="sg-modal-box"/);
  assert.match(playgroundSource, /className="sg-command-select"/);
  assert.match(playgroundSource, /className="sg-command-visualizer-choice" aria-label=\{spec\.title\} aria-pressed=\{on\}/);
  assert.match(playgroundSource, /baseStripTokens/);
  assert.match(playgroundSource, /firstField\.focus\(\{\s*preventScroll:\s*true\s*\}\)/);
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

test("custom.css enforces tonal hover, single-ring search, full-width popover corridor, centered +N, and smooth Assistant cap", async () => {
  const legacyStart = cssSource.indexOf("/* Legacy command visualizer controls.");
  const legacyEnd = cssSource.indexOf("/* Unified AR-style Diffusion command builder controls", legacyStart);
  assert.ok(legacyStart >= 0 && legacyEnd > legacyStart, "Could not locate legacy visualizer CSS section");
  const legacyCss = cssSource.slice(legacyStart, legacyEnd);

  assert.doesNotMatch(legacyCss, /translateY\(-1px\)|scale\(1\.015\)/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-visualizer-choice\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-visualizer-tab\s*\{[^}]*background-color:\s*transparent;/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-action-btn\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-action-btn\[data-copied="true"\]\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-recipe-rating-btn\s*\{[^}]*background-color:\s*transparent;[^}]*color:\s*inherit;/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-modal-close-btn\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-modal-close-btn:focus-visible\s*\{[^}]*outline:\s*2px solid #C54E36;[^}]*border-color:\s*#C54E36;/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-select\s*\{/);
  assert.match(legacyCss, /\.sg-command-visualizer \.sg-command-input:focus-visible/);
  assert.match(legacyCss, /:where\(\.sg-command-visualizer-tab, \.sg-recipe-rating-btn\):focus-visible\s*\{[^}]*z-index:\s*1;/);

  assert.match(cssSource, /:where\(#navbar, #sidebar-content, #navigation-items, #mobile-nav, #content-area, #content-side-layout, \.sg-command-visualizer, \.sgc-dir, \.sgc-recipe-tags\),\s*:where\(#navbar, #sidebar-content, #navigation-items, #mobile-nav, #content-area, #content-side-layout, \.sg-command-visualizer, \.sgc-dir\) :where\(button, select, option, input, textarea\)\s*\{[^}]*text-rendering:\s*geometricPrecision;[^}]*font-kerning:\s*normal;[^}]*font-feature-settings:\s*"kern" 1;[^}]*font-optical-sizing:\s*none;/);
  assert.match(cssSource, /:where\(pre, code, kbd, samp, \.katex, \.katex \*\)\s*\{[^}]*text-rendering:\s*auto;/);
  assert.match(cssSource, /body:has\(\.sg-modal-backdrop\) #navbar\s*\{[^}]*z-index:\s*1;/);
  assert.match(cssSource, /body:has\(\.sg-modal-backdrop\) #content-area\s*\{[^}]*position:\s*relative;[^}]*z-index:\s*60;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-sel-choices\[data-stacked="true"\]\s*\{[^}]*display:\s*grid !important;[^}]*grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\);/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-controls\s*\{[^}]*gap:\s*0 !important;[^}]*border:\s*1px solid var\(--sg-line\);/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-modal-box:not\(dialog\),\s*\.sg-command-visualizer dialog\.sg-modal-box\[open\]\s*\{[^}]*max-height:\s*min\(82dvh,\s*calc\(100% - 24px - var\(--sg-dialog-inset, 0px\)\)\) !important;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-cmd-diff-inner\s*\{[^}]*width:\s*max-content;[^}]*min-width:\s*100%;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sgc-dir-row > \.sgc-dir-pills\s*\{\s*display:\s*none;\s*\}[\s\S]*\.sgc-dir-mobile-select-wrap\s*\{[^}]*display:\s*block;[^}]*width:\s*100%;[\s\S]*\.sgc-dir-mobile-select\s*\{[^}]*display:\s*flex;/);
  assert.match(cssSource, /\.sgc-dir-options\s*\{[^}]*top:\s*calc\(100% \+ 4px\);[^}]*width:\s*100%;/);
  assert.match(cssSource, /\.sg-dep-stepper-field\s*\{\s*display:\s*inline-flex;[^}]*align-items:\s*center;/);
  assert.match(cssSource, /\.sgd-builder-select-menu\s*\{[^}]*top:\s*calc\(100% \+ 4px\);[^}]*min-width:\s*100%;[^}]*width:\s*max-content;/);
  assert.match(cssSource, /\.sg-dep-resources-bar\s*\{[^}]*display:\s*flex;[^}]*flex-wrap:\s*wrap;/);
  assert.match(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\) :not\(pre\) > code\s*\{[^}]*padding:\s*1px 4px;/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\) input\[type="checkbox"\]\s*\{[^}]*margin-top:\s*0 !important;/);
  assert.match(cssSource, /\.sgc-tag-more-wrap\[data-dismissed="true"\] \.sgc-tag-more-pop-wrap\s*\{\s*transition:\s*none;\s*\}/);
  assert.match(cssSource, /\.sg-modal-body,\s*\.sg-modal-box/);
  assert.doesNotMatch(cssSource, /\.sgc-model-grid--compact/);
  assert.match(cssSource, /\.sgc-dir-search:focus-visible\s*\{[^}]*outline:\s*none;[^}]*box-shadow:/);
  assert.match(cssSource, /\.sgc-model-card-tags\s*\{[^}]*flex-wrap:\s*nowrap;/);
  assert.match(cssSource, /\.sgc-model-tag:focus-visible\s*\{\s*border-color:\s*#D45D44;/);
  assert.doesNotMatch(cssSource, /\.sgc-tag-more-btn:focus-visible\s*\{[^}]*outline:/);
  assert.match(cssSource, /\.sgc-model-item:has\([^{]+\)\s*\{[^}]*z-index:\s*20;/);
  assert.match(cssSource, /\.sgc-model-card-link\s*\{[^}]*z-index:\s*1;/);
  assert.match(cssSource, /\.sgc-tag-more-btn\s*\{[^}]*z-index:\s*16;[^}]*font-family:\s*inherit;[^}]*text-align:\s*center;/);
  assert.doesNotMatch(cssSource, /\.sgc-tag-more-btn\s*\{[^}]*padding:\s*0 7px;/);
  assert.match(cssSource, /\.sgc-tag-more-pop-wrap\s*\{[^}]*bottom:\s*calc\(100% - 8px\);[^}]*z-index:\s*15;[^}]*pointer-events:\s*none;/);
  assert.match(cssSource, /\.sgc-tag-more-wrap:not\(\[data-dismissed="true"\]\):is\(:hover, :focus-within, \[data-open="true"\]\) \.sgc-tag-more-pop-wrap\s*\{[^}]*opacity:\s*1;/);
  assert.match(cssSource, /\.sgc-tag-more-wrap:not\(\[data-dismissed="true"\]\):is\(:hover, :focus-within, \[data-open="true"\]\) \.sgc-tag-more-pop\s*\{[^}]*pointer-events:\s*auto;/);

  const darkDirStart = cssSource.indexOf("html.dark .sgc-dir-bar");
  const darkDirEnd = cssSource.indexOf("/* Bold text", darkDirStart);
  assert.ok(darkDirStart >= 0 && darkDirEnd > darkDirStart, "Could not locate dark directory CSS section");
  const darkDirCss = cssSource.slice(darkDirStart, darkDirEnd);
  assert.doesNotMatch(darkDirCss, /148,\s*163,\s*184|rgb\(251,\s*146,\s*60\)/);
  assert.doesNotMatch(cssSource, /\.sgc-recipe-tags > a[^{]*\{[^}]*text-decoration:\s*underline/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-sizer\s*\{[^}]*font-weight:\s*600;[^}]*padding-right:\s*6px;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-menu\s*\{[^}]*top:\s*calc\(100% \+ 4px\);[^}]*min-width:\s*100%;[^}]*width:\s*max-content;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-menu\[data-align="end"\]\s*\{[^}]*left:\s*auto;[^}]*right:\s*0;/);
  assert.match(cssSource, /@media \(min-width: 641px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-row\s*\{[^}]*grid-template-columns:\s*var\(--sg-label-col\) minmax\(0, 1fr\);[^}]*align-items:\s*start;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-axes > \* \+ \*\s*\{[^}]*border-top:\s*1px solid var\(--sg-hairline\);/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer \.sg-pg-controls \.sg-pg-base,\s*\.sg-command-visualizer \.sg-pg-controls \.sg-pg-axis\s*\{\s*border:\s*0 !important;/);
  assert.match(cssSource, /html\.dark \.sg-command-visualizer \.sg-command-select-menu,\s*\[data-theme="dark"\] \.sg-command-visualizer \.sg-command-select-menu\s*\{[^}]*background-color:\s*#2c2c2f;/);
  assert.match(cssSource, /#page-context-menu > #page-context-menu-button\s*\{[^}]*min-height:\s*34px\s*!important;/);
  assert.match(cssSource, /#page-context-menu > button:hover\s*\{[^}]*background-color:\s*#f3f3f3 !important;/);
  assert.doesNotMatch(cssSource, /#page-context-menu-button\.text-gray-600/);
  assert.match(cssSource, /@keyframes sg-feedback-confetti-dots\s*\{[\s\S]*@keyframes sg-feedback-confetti-ribbons\s*\{/);
  assert.doesNotMatch(cssSource, /@keyframes sg-feedback-yes-pop/);
  assert.match(cssSource, /#feedback-thumbs-up\.border-gray-500 > svg\s*\{[^}]*fill:\s*currentColor;[^}]*animation:\s*sg-feedback-thumb-pop 300ms/);
  assert.match(cssSource, /@media \(prefers-reduced-motion: reduce\)\s*\{[\s\S]*#feedback-thumbs-up\.border-gray-500::before,\s*#feedback-thumbs-up\.border-gray-500::after\s*\{[^}]*display:\s*none !important;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-input:focus,\s*\.sg-command-visualizer \.sg-command-input:focus-visible\s*\{[^}]*border-color:\s*#C54E36 !important;/);
  assert.match(cssSource, /:is\(html\.dark, \[data-theme="dark"\]\) \.sg-command-visualizer \.sg-command-input:focus,\s*:is\(html\.dark, \[data-theme="dark"\]\) \.sg-command-visualizer \.sg-command-input:focus-visible\s*\{[^}]*border-color:\s*#E06D53 !important;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-modal-body \.sg-command-input\s*\{[^}]*height:\s*44px !important;[^}]*padding:\s*0 12px !important;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-table\s*\{[^}]*font-size:\s*var\(--sg-text-sm\);/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer \.sg-bench-table\s*\{[^}]*font-variant-numeric:\s*tabular-nums;/);
  assert.match(cssSource, /:is\(html\.dark, \[data-theme="dark"\]\) :where\(\.sg-command-visualizer, \.sgc-dir\) :not\(pre\) > code\s*\{[^}]*color:\s*#ededed;/);
  assert.match(deploymentSource, /className="sg-command-visualizer-choice sg-multi-chip"/);
  assert.match(deploymentSource, /isCommentOnlyCommand/);
  assert.match(deploymentSource, /formInput:\s*\{\s*height:\s*"34px",\s*padding:\s*"0 10px",/);
  assert.match(playgroundSource, /formInput:\s*\{\s*height:\s*"34px",\s*padding:\s*"0 10px",/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer-choice\[aria-disabled="false"\]:active|\.sgd-command-builder button:not\(:disabled\):not\(\[data-blocked="true"\]\):active/);
  assert.doesNotMatch(deploymentSource, /<select\b/);
  assert.doesNotMatch(playgroundSource, /<select\b/);
  assert.doesNotMatch(directorySource, /<select\b/);
  assert.doesNotMatch(deploymentSource, />⚠️ |>ℹ️ /);
  assert.doesNotMatch(playgroundSource, /⚠️ /);
  assert.match(cssSource, /\.sg-agentx \.sg-agentx-win-actions\s*\{[^}]*grid-template-columns:\s*repeat\(3, minmax\(0, 1fr\)\);/);
  assert.match(cssSource, /\.sg-agentx \.sg-agentx-tabs\s*\{[^}]*flex-wrap:\s*nowrap !important;/);
  assert.match(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\) input\[type="checkbox"\]\s*\{[^}]*accent-color:\s*#D45D44;/);
  assert.match(cssSource, /\.sg-mamba-calc \.sg-mamba-grid\s*\{[^}]*grid-template-columns:\s*1fr !important;/);
  assert.match(cssSource, /\.sg-specbundle \.sg-specbundle-card\s*\{[^}]*flex-direction:\s*column !important;[^}]*align-items:\s*stretch !important;/);

  const axStyles = agentxSource.slice(agentxSource.indexOf("// ==== 5. Styles ===="));
  assert.doesNotMatch(axStyles, /#1f2937|#111827|#374151|⧉|🔗|⚠️/);
  assert.match(axStyles, /className="not-prose sg-command-visualizer sg-agentx"/);
  assert.match(axStyles, /winBar:\s*\{[^}]*alignItems:\s*"flex-start"/);
  assert.match(axStyles, /segNum:\s*\(on\)\s*=>\s*\(\{[^}]*padding:\s*0/);
  assert.match(axStyles, /const cleanAgentxText = /);
  assert.match(axStyles, /className="sg-agentx-card"/);

  // Legacy autoregressive/*.jsx deployment pickers are deprecated and replaced by <Deployment /> configs.
  assert.equal(existsSync(new URL("src/snippets/autoregressive/", root)), false);

  const specbundleSource = readFileSync(new URL("src/snippets/specbundle/specbundle-deployment.jsx", root), "utf8");
  assert.doesNotMatch(specbundleSource, /#1f2937|#111827|#374151|#4b5563|#9ca3af/i);
  assert.match(specbundleSource, /sg-command-visualizer sg-specbundle/);
  assert.match(specbundleSource, /htmlFor=\{inputId\}/);
  assert.match(specbundleSource, /Model &amp; Connection/);
  assert.match(specbundleSource, /Server Options/);

  const dsR1Source = readFileSync(new URL("src/snippets/configs/deepseek-ai/deepseek-r1-basic.jsx", root), "utf8");
  const { config: dsR1Config } = await import("data:text/javascript," + encodeURIComponent(dsR1Source));
  for (const combo of [
    { hw: "b200", quantization: "fp8", strategy: ["tp"], thinking: "enabled", toolcall: "enabled" },
    { hw: "b300", quantization: "fp4", strategy: ["tp", "mtp"], thinking: "disabled", toolcall: "disabled" },
    { hw: "mi355x", quantization: "fp8", strategy: ["tp", "ep"], thinking: "enabled", toolcall: "disabled" },
    { hw: "h200", quantization: "fp8", strategy: ["tp", "dp"], thinking: "enabled", toolcall: "enabled" },
  ]) {
    const out = dsR1Config.resolveCommand(combo);
    for (const line of out.split("\n")) {
      if (line.trimStart().startsWith("#")) continue;
      assert.doesNotMatch(line, /#.*\\$/, `Broken Bash continuation comment in ${JSON.stringify(combo)}: ${line}`);
      assert.doesNotMatch(line, /# Optional:/, `Inline comment inside command body in ${JSON.stringify(combo)}: ${line}`);
    }
  }

  const qwenCalcSource = readFileSync(new URL("src/snippets/_qwen38_mamba_ratio_calculator.jsx", root), "utf8");
  const parsePosInt = extractFn(
    qwenCalcSource,
    "  const parsePositiveInt = (raw) => {",
    "\n  const L =",
    "parsePositiveInt",
  )();
  assert.equal(parsePosInt("5120"), 5120);
  assert.equal(parsePosInt(" 64 "), 64);
  assert.ok(Number.isNaN(parsePosInt("5120abc")));
  assert.ok(Number.isNaN(parsePosInt("12.5")));
  assert.ok(Number.isNaN(parsePosInt("0")));
  assert.ok(Number.isNaN(parsePosInt("-10")));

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

  assert.match(darkDirCss, /div:has\(> #chat-assistant-sheet\[aria-hidden="false"\]\) ~ \* #content-side-layout\s*\{[^}]*display:\s*none;/);
  assert.match(darkDirCss, /div:has\(> #chat-assistant-sheet\[aria-hidden="false"\]\) ~ \* #content-area\s*\{[^}]*width:\s*100%;/);
  assert.match(darkDirCss, /:has\(> #chat-assistant-sheet\[aria-hidden="false"\]\)\s*\{[^}]*max-width:\s*max\(27\.5rem,\s*100vw - 54rem\)/);
});

test("Round 2 rating stability, Playground Inherited base layout, AgentX badges, and icon parity invariants hold", () => {
  // Rating bar: zero dash fallback, zero disabled flicker during GET, fixed count slot, prefetch & POST-only rev guard
  const ratingBlock = deploymentSource.slice(deploymentSource.indexOf("const RATINGS_ENDPOINT"), deploymentSource.indexOf("const renderUiIcon"));
  assert.match(ratingBlock, /ratingInflightRef = useRef\(new Map\(\)\)/);
  assert.match(ratingBlock, /ratingPostInFlightRef = useRef\(\{\}\)/);
  const ratingJsx = deploymentSource.slice(deploymentSource.indexOf("sg-recipe-rating-bar"), deploymentSource.indexOf("sg-recipe-rating-bar") + 2200);
  assert.doesNotMatch(ratingJsx, /\\u2013/);
  assert.doesNotMatch(ratingJsx, /opacity:\s*rating \? 1 : 0\.45/);
  assert.doesNotMatch(ratingJsx, /disabled=\{ratingBusy \|\| !rating\}/);
  assert.match(ratingJsx, /aria-disabled=\{ratingBusy\}/);
  assert.doesNotMatch(ratingJsx, /minWidth:\s*"15px"/);
  assert.match(deploymentSource, /gridTemplateColumns:\s*"minmax\(50px, 1fr\) 1px minmax\(50px, 1fr\)"/);
  assert.equal(depStyles.ratingGroup.borderRadius, "9999px");
  assert.equal(depStyles.ratingDivider.height, "14px");
  assert.equal(depStyles.ratingButton("up", false, false).height, "26px");
  assert.equal(depStyles.ratingButton("up", false, false).lineHeight, "1");
  assert.match(ratingJsx, /renderUiIcon\("up",\s*14\)/);
  assert.match(ratingJsx, /renderUiIcon\("down",\s*14\)/);
  assert.match(deploymentSource, /const box = name === "up" \|\| name === "down" \? 18 : 16;/);
  assert.doesNotMatch(deploymentSource, /if \(name === "down"\)[\s\S]{0,160}translateY\(0\.5px\)/);

  // Reproduce icon uses unified V5 16x16 play path (no lightning polygon)
  const benchIconBlock = deploymentSource.slice(deploymentSource.indexOf('if (name === "bench")'), deploymentSource.indexOf('if (name === "close")'));
  assert.doesNotMatch(benchIconBlock, /<polygon/);
  assert.match(benchIconBlock, /M3\.9 4\.15c0-1\.15/);

  // Playground Copy Failed layer uses 14px warning, Submit uses upload, GitHub CTA uses external
  assert.match(playgroundSource, /renderUiIcon\("warning",\s*14\)/);
  assert.match(playgroundSource, /renderUiIcon\("upload"\)/);
  assert.match(playgroundSource, /Open submission on GitHub<\/span>\s*\{renderUiIcon\("external",\s*14\)\}/);
  assert.match(playgroundSource, /<span>Switch base<\/span>\s*\{renderUiIcon\("arrow-right",\s*14\)\}/);

  // Unified AR-style Diffusion Builder uses AR Copy/cURL/Env header controls and frameless steppers
  assert.match(deploymentSource, /className="not-prose sg-command-visualizer sgd-ar-builder"/);
  assert.match(deploymentSource, /renderUiIcon\("curl"\)\}\s*<span>cURL<\/span>/);
  assert.match(deploymentSource, /renderUiIcon\("env"\)\}\s*<span>Env<\/span>/);
  assert.match(deploymentSource, /className="sg-dep-stepper-field"/);

  // AgentX step badges use integer typography without transform hacks and maintain V5 16x16 stroke parity
  const agentxSrc = readFileSync(new URL("src/snippets/_agentx.jsx", root), "utf8");
  assert.doesNotMatch(agentxSrc, /transform:\s*"translateY\(1px\)"\s*\}\}>\{i \+ 1\}/);
  assert.match(agentxSrc, /segNum:\s*\(on\)\s*=>\s*\(\{[\s\S]*?fontSize:\s*"var\(--sg-text-xs\)",[\s\S]*?lineHeight:\s*"18px"/);
  assert.match(agentxSrc, /viewBox:\s*"0 0 16 16"[\s\S]{0,80}strokeWidth:\s*1\.429/);

  // Community Notes uses monochrome SVGs instead of colored emojis or raw Unicode toggle glyphs
  const commSrc = readFileSync(new URL("src/snippets/_community.jsx", root), "utf8");
  assert.doesNotMatch(commSrc, /👍|👎|▾|▸/);
  assert.match(commSrc, /renderIcon\("github",\s*14\)/);

  // Playground Inherited base adaptive single-line / col-2 wrap with content-sized compact actions on desktop and mobile
  assert.match(cssSource, /@media \(min-width: 641px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-base\s*\{[^}]*grid-template-columns:\s*var\(--sg-label-col\) minmax\(0, 1fr\);/);
  assert.match(cssSource, /@media \(min-width: 641px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-base-body\s*\{[^}]*grid-column:\s*2;[^}]*flex-wrap:\s*wrap;[^}]*justify-content:\s*space-between;/);
  assert.match(cssSource, /@media \(min-width: 641px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-base-info\s*\{[^}]*flex:\s*0 0 auto !important;/);
  assert.match(cssSource, /@media \(min-width: 641px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-base-actions\s*\{[^}]*display:\s*inline-flex !important;[^}]*width:\s*auto;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-base-actions\s*\{[^}]*display:\s*inline-flex !important;[^}]*width:\s*auto;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{[\s\S]*\.sg-command-visualizer \.sg-pg-base-actions \.sg-command-action-btn\s*\{[^}]*width:\s*auto;/);

  // Pointer-tracking slider thumb/fill (zero pointer lag) with zero-shift value sizer and smooth toggle/tab transitions across Cookbook
  assert.match(playgroundSource, /className="sg-pg-slider-wrap"[\s\S]{0,1200}className="sg-pg-slider-thumb"[\s\S]{0,1200}className="sg-pg-slider-val-sizer"/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer \.sg-pg-slider-fill\s*\{[^}]*transition:\s*width/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer \.sg-pg-slider-thumb\s*\{[^}]*left 200ms/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-val\s*\{[^}]*display:\s*inline-grid !important;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-track\s*\{[^}]*width:\s*calc\(100% - 10px\);[^}]*margin:\s*0 5px;[^}]*height:\s*6px;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-tick\s*\{[^}]*top:\s*2px;[^}]*width:\s*2px;[^}]*height:\s*2px;/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer \.sg-pg-slider-val-live\s*\{[^}]*transform:\s*translateY\(/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-val-live[\s\S]*text-box-trim:\s*trim-both/);
  assert.match(cssSource, /\.sg-dep-disclosure-chevron\s*\{[^}]*transition:\s*transform 160ms var\(--sgdb-ease\);/);
  assert.match(cssSource, /\.sg-command-visualizer-choice,[\s\S]{0,500}background-color 160ms cubic-bezier\(0\.22, 1, 0\.36, 1\)/);

  // Auto-detect parenthetical wrapping prevents mid-flag line breaks like "(--skip-" / "launch-server)"
  assert.match(deploymentSource, /const renderAutoParenthetical =/);
  assert.match(playgroundSource, /const renderAutoParenthetical =/);
  const specParentheticalSrc = readFileSync(new URL("src/snippets/specbundle/specbundle-deployment.jsx", root), "utf8");
  assert.match(specParentheticalSrc, /const renderAutoParenthetical =/);
  assert.match(specParentheticalSrc, /renderAutoParenthetical\(item\.subtitle\)/);

  // Round 3 micro-polishes: red selected No feedback, tightened prose inline code, Diffusion badge/stepper centering, SpecBundle checkbox alignment, Benchmark version tag alignment
  assert.match(cssSource, /#feedback-thumbs-down\.border-gray-500,[\s\S]{0,180}background-color:\s*#fef2f2 !important;[\s\S]{0,120}color:\s*#b91c1c !important;/);
  assert.match(cssSource, /:is\(html\.dark, \[data-theme="dark"\]\) #feedback-thumbs-down\.border-gray-500,[\s\S]{0,180}background-color:\s*#2d1616 !important;[\s\S]{0,120}color:\s*#fca5a5 !important;/);
  assert.match(cssSource, /\.prose :not\(pre\) > code:not\(\[class\*="language-"\]\):not\(\.not-prose \*\)\s*\{[^}]*padding:\s*1px 4px;[^}]*border-radius:\s*5px;/);
  assert.match(cssSource, /\.sg-dep-stepper input\s*\{[^}]*padding:\s*0;[^}]*line-height:\s*normal;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-ver code\s*\{[^}]*display:\s*inline-flex;[^}]*align-items:\s*center;/);
  const specSrc = readFileSync(new URL("src/snippets/specbundle/specbundle-deployment.jsx", root), "utf8");
  assert.match(specSrc, /className="sg-checkbox-row"/);
  assert.doesNotMatch(specSrc, /transform:\s*'translateY\(1px\)'/);

  // One Deployment label column, symmetric 8px row bands, matched 28px label/pill heights, visible benchmark horizontal scrollbar, and zero stale lightning Reproduce copy
  assert.equal(depStyles.selectorRowLabel.width, "var(--sg-label-col)");
  assert.equal(depStyles.cardColumn.gap, "8px");
  assert.equal(depStyles.vendorRow.alignItems, "flex-start");
  assert.equal(depStyles.vendorRowSeparated.alignItems, "flex-start");
  assert.equal(depStyles.vendorRowSeparated.paddingTop, "8px");
  assert.equal(depStyles.selectorRowSeparated.paddingTop, "8px");
  assert.equal(depStyles.vendorLabel.minHeight, "28px");
  assert.equal(depStyles.selectorRowLabel.minHeight, "28px");
  assert.equal(depStyles.fixedChoicePill.minHeight, "28px");
  assert.equal(depStyles.hwChoiceBase.minHeight, "28px");
  assert.equal(depStyles.multiChipBase.minHeight, "28px");
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-scroll::-webkit-scrollbar-thumb\s*\{[^}]*background-color:\s*var\(--sg-sb-thumb\);/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-scroll\s*\{[^}]*scrollbar-width:\s*thin;[^}]*scrollbar-color:/);
  assert.doesNotMatch(deploymentSource, /⚡\s*Reproduce/);
  const mistral4Mdx = readFileSync(new URL("cookbook/autoregressive/Mistral/Mistral-Large-4.mdx", root), "utf8");
  assert.doesNotMatch(mistral4Mdx, /⚡\s*Reproduce/);
});

test("Deployment rating GET/POST race recovers real counts on failed vote and preserves saved votes over stale GETs", async () => {
  const createRatingActions = extractFn(
    deploymentSource,
    "  const createRatingActions =",
    "\n  const ratingActions =",
    "createRatingActions",
    ["AbortController"],
  )(AbortController);

  const deferred = () => {
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => {
      resolve = res;
      reject = rej;
    });
    return { promise, resolve, reject };
  };

  const jsonRes = (ok, payload) => ({
    ok,
    json: async () => payload,
  });

  const makeHarness = () => {
    const requests = [];
    const fetchImpl = (url, init = {}) => {
      const d = deferred();
      requests.push({ url, method: init.method || "GET", body: init.body ? JSON.parse(init.body) : null, ...d });
      return d.promise;
    };
    let state = { cache: {}, available: true, hasSucceeded: false, busyById: {}, errorById: {} };
    const setRatings = (updater) => {
      state = typeof updater === "function" ? updater(state) : updater;
    };
    const refs = {
      rev: { current: {} },
      inflight: { current: new Map() },
      postInFlight: { current: {} },
      pendingGet: { current: {} },
    };
    const actions = createRatingActions({
      endpoint: "https://ratings.example/",
      fetchImpl,
      refs,
      setRatings,
    });
    return { actions, requests, refs, getState: () => state };
  };

  // 1. Start GET -> vote before GET resolves -> fail POST -> resolve GET -> real counts and prior vote restored.
  {
    const { actions, requests, getState } = makeHarness();
    const id = "/cookbook/test|h200-fp8";
    const getP = actions.fetchRecipeRating(id, true);
    const postP = actions.castVote(id, "up", getState().cache[id] || null, !!getState().busyById[id], "fp1");
    assert.equal(requests.length, 2);
    assert.equal(requests[0].method, "GET");
    assert.equal(requests[1].method, "POST");

    requests[1].resolve(jsonRes(false, null));
    await postP;
    assert.equal(getState().busyById[id], false);
    assert.equal(getState().errorById[id], "Could not save vote.");
    assert.equal(getState().cache[id], undefined);
    // Original GET is still in flight, so no duplicate refetch should start yet.
    assert.equal(requests.length, 2);

    requests[0].resolve(jsonRes(true, { up: 7, down: 1, mine: "up" }));
    await getP;
    assert.deepEqual(getState().cache[id], { up: 7, down: 1, mine: "up" });
  }

  // 2. Start GET -> vote before GET resolves -> GET resolves during POST -> POST rejects -> preserved GET restores counts.
  {
    const { actions, requests, getState } = makeHarness();
    const id = "/cookbook/test|b200-fp4";
    const getP = actions.fetchRecipeRating(id, true);
    const postP = actions.castVote(id, "up", null, false, "fp2");

    requests[0].resolve(jsonRes(true, { up: 7, down: 1, mine: "down" }));
    await getP;
    assert.equal(getState().cache[id], undefined);

    requests[1].reject(new Error("network down"));
    await postP;
    assert.deepEqual(getState().cache[id], { up: 7, down: 1, mine: "down" });
    assert.equal(getState().errorById[id], "Could not save vote.");
    assert.equal(getState().busyById[id], false);
  }

  // 3. Failed POST with no cached value and no pending GET triggers a recovery GET once POST guards clear.
  {
    const { actions, requests, getState } = makeHarness();
    const id = "/cookbook/test|gb300-fp4";
    const postP = actions.castVote(id, "up", null, false, "fp3");
    assert.equal(requests.length, 1);
    requests[0].resolve(jsonRes(false, null));
    await postP;
    assert.equal(requests.length, 2);
    assert.equal(requests[1].method, "GET");

    requests[1].resolve(jsonRes(true, { up: 4, down: 2, mine: "none" }));
    await new Promise((r) => setTimeout(r, 0));
    assert.deepEqual(getState().cache[id], { up: 4, down: 2, mine: "none" });
  }

  // 4. Successful POST followed by a stale GET keeps the saved POST vote visible.
  {
    const { actions, requests, getState } = makeHarness();
    const id = "/cookbook/test|h100-bf16";
    const getP = actions.fetchRecipeRating(id, true);
    const postP = actions.castVote(id, "up", null, false, "fp4");

    requests[1].resolve(jsonRes(true, { up: 8, down: 1, mine: "up" }));
    await postP;
    assert.deepEqual(getState().cache[id], { up: 8, down: 1, mine: "up" });

    requests[0].resolve(jsonRes(true, { up: 7, down: 1, mine: "none" }));
    await getP;
    assert.deepEqual(getState().cache[id], { up: 8, down: 1, mine: "up" });
  }

  // 5. Stale GET resolves while POST is in flight, then POST succeeds -> saved POST vote wins and pending GET clears.
  {
    const { actions, requests, refs, getState } = makeHarness();
    const id = "/cookbook/test|h200-bf16";
    const getP = actions.fetchRecipeRating(id, true);
    const postP = actions.castVote(id, "up", null, false, "fp5");

    requests[0].resolve(jsonRes(true, { up: 7, down: 1, mine: "none" }));
    await getP;
    requests[1].resolve(jsonRes(true, { up: 9, down: 1, mine: "up" }));
    await postP;
    assert.deepEqual(getState().cache[id], { up: 9, down: 1, mine: "up" });
    assert.equal(refs.pendingGet.current[id], undefined);
  }
});

test("Playground writeClipboard fallback mounts textarea inside active modal dialog and cleans up in finally", async () => {
  const makeFakeContainer = (name, props = {}) => {
    const children = [];
    const container = {
      name,
      children,
      ...props,
      appendChild(el) {
        children.push(el);
        el.parentNode = container;
        return el;
      },
      removeChild(el) {
        const idx = children.indexOf(el);
        if (idx >= 0) children.splice(idx, 1);
        el.parentNode = null;
        return el;
      },
    };
    return container;
  };

  const runCopy = async ({ dialogOpen, execImpl }) => {
    const body = makeFakeContainer("body");
    const dialog = makeFakeContainer("dialog", { open: dialogOpen, isConnected: dialogOpen });
    const mountedTargets = [];
    let selected = false;
    const prevFocus = { isConnected: true, focused: false, focus() { this.focused = true; } };
    const fakeDoc = {
      body,
      activeElement: prevFocus,
      querySelector: (sel) => (sel === "dialog[open]" && dialogOpen ? dialog : null),
      createElement: (tag) => ({
        tag,
        value: "",
        style: {},
        parentNode: null,
        setAttribute() {},
        focus() {},
        select() {
          selected = true;
          mountedTargets.push(this.parentNode && this.parentNode.name);
        },
        setSelectionRange() {},
      }),
      execCommand: execImpl,
    };
    const fakeNav = {
      clipboard: {
        writeText: async () => { throw new Error("blocked"); },
      },
    };
    const activeDialogRef = { current: dialogOpen ? dialog : null };
    const writeClipboard = extractFn(
      playgroundSource,
      "  const writeClipboard = async (text) => {",
      "\n  useEffect(() => {\n    if (copyTimerRef.current)",
      "writeClipboard",
      ["navigator", "document", "activeDialogRef"],
    )(fakeNav, fakeDoc, activeDialogRef);
    const ok = await writeClipboard("curl http://localhost:30000");
    return { ok, selected, mountedTargets, dialogChildren: dialog.children.length, bodyChildren: body.children.length, prevFocused: prevFocus.focused };
  };

  // Active modal dialog: mounts inside dialog, selects, copies, removes in finally, restores focus.
  const modalRes = await runCopy({ dialogOpen: true, execImpl: () => true });
  assert.equal(modalRes.ok, true);
  assert.equal(modalRes.selected, true);
  assert.deepEqual(modalRes.mountedTargets, ["dialog"]);
  assert.equal(modalRes.dialogChildren, 0);
  assert.equal(modalRes.bodyChildren, 0);
  assert.equal(modalRes.prevFocused, true);

  // Exception during execCommand: returns false and still cleans up textarea in finally.
  const errRes = await runCopy({ dialogOpen: true, execImpl: () => { throw new Error("copy failed"); } });
  assert.equal(errRes.ok, false);
  assert.equal(errRes.dialogChildren, 0);
  assert.equal(errRes.bodyChildren, 0);

  // No open dialog: falls back to document.body and removes textarea in finally.
  const bodyRes = await runCopy({ dialogOpen: false, execImpl: () => true });
  assert.equal(bodyRes.ok, true);
  assert.deepEqual(bodyRes.mountedTargets, ["body"]);
  assert.equal(bodyRes.bodyChildren, 0);
});

test("Legacy picker deprecation, runtime bug guards, and website-wide copy invariants hold", () => {
  // Legacy autoregressive snippet directory is deprecated and removed.
  assert.equal(existsSync(new URL("src/snippets/autoregressive", root)), false);

  // _agentx.jsx missing-data guard runs before const S and never references S.code.
  const agentxSrc = readFileSync(new URL("src/snippets/_agentx.jsx", root), "utf8");
  const missingDataIdx = agentxSrc.indexOf("if (!data || !data.cells)");
  const constSIdx = agentxSrc.indexOf("const S =");
  assert.ok(missingDataIdx > 0 && constSIdx > missingDataIdx);
  assert.doesNotMatch(agentxSrc.slice(missingDataIdx, missingDataIdx + 200), /style=\{S\./);

  // _deployment.jsx renderBuilderRow declares isCurrentSoft and softNoteText locally.
  const builderDimStart = deploymentSource.indexOf("const renderBuilderRow = (dim, separated = true) => {");
  const builderDimEnd = deploymentSource.indexOf("const summarizeOverrides =", builderDimStart);
  const builderDimBlock = deploymentSource.slice(builderDimStart, builderDimEnd);
  assert.match(builderDimBlock, /const isCurrentSoft =/);
  assert.match(builderDimBlock, /const softNoteText =/);

  // Benchmark labels and renderWarn inline code / https link support.
  assert.match(deploymentSource, /\["tokens_per_sec_per_gpu",\s*"Throughput per GPU",\s*"tok\/s"\]/);
  assert.match(deploymentSource, /\["interactivity",\s*"Interactivity",\s*"tokens\/s\/user"/);
  assert.match(deploymentSource, /<span>Measured on SGLang<\/span>/);
  assert.match(deploymentSource, /renderWarn\(entry\.notes\)/);
  assert.match(deploymentSource, /https:\\\/\\\/\[\^\)\]\+/);

  // Playground GitHub issue fallback uses config.modelName rather than a hardcoded model.
  assert.doesNotMatch(playgroundSource, /gh\.cookbookModel \|\| "deepseek-ai\/deepseek-v4"/);
  assert.match(playgroundSource, /gh\.cookbookModel \|\| config\.modelName \|\| ""/);

  // Omni overview card uses a clean Mintlify route without trailing .mdx.
  const omniIntro = readFileSync(new URL("cookbook/omni/intro.mdx", root), "utf8");
  assert.doesNotMatch(omniIntro, /FishAudio\/S2-Pro\.mdx/);
  assert.match(omniIntro, /href="\/cookbook\/omni\/FishAudio\/S2-Pro"/);
});

test("Cross-component universal visual regression gate enforces container queries, symmetric controls, contrast, flip menus, and scrollbars", () => {
  const communitySrc = readFileSync(new URL("src/snippets/_community.jsx", root), "utf8");
  const popularSrc = readFileSync(new URL("src/snippets/_popular_models.jsx", root), "utf8");
  const specbundleSrc = readFileSync(new URL("src/snippets/specbundle/specbundle-deployment.jsx", root), "utf8");
  const agentxSrc = readFileSync(new URL("src/snippets/_agentx.jsx", root), "utf8");
  const mambaFiles = [
    "src/snippets/_kimi_k3_mamba_ratio_calculator.jsx",
    "src/snippets/_kimi_k31_mamba_ratio_calculator.jsx",
    "src/snippets/_qwen38_mamba_ratio_calculator.jsx",
  ];

  // 1. Universal not-prose isolation on every interactive Cookbook component root
  for (const [name, src] of [
    ["_deployment.jsx", deploymentSource],
    ["_playground.jsx", playgroundSource],
    ["_agentx.jsx", agentxSrc],
    ["_community.jsx", communitySrc],
    ["_model_directory.jsx", directorySource],
    ["specbundle-deployment.jsx", specbundleSrc],
  ]) {
    assert.match(src, /\bnot-prose\b/, `${name} root must opt out of Mintlify prose typography via not-prose`);
  }
  for (const calcFile of mambaFiles) {
    const calcSrc = readFileSync(new URL(calcFile, root), "utf8");
    assert.match(calcSrc, /\bnot-prose\b/, `${calcFile} root must include not-prose`);
    assert.match(calcSrc, /codeBoxStyle\s*=\s*\{[^}]*padding:\s*0\b/, `${calcFile} code box must use zero outer padding around header and pre`);
  }

  // 2. Universal ban on asymmetric vertical padding and leaf-text transform workarounds
  assert.doesNotMatch(cssSource, /\.sg-command-action-btn\s+span\s*\{[^}]*transform:\s*translateY/);
  assert.doesNotMatch(cssSource, /\.sgc-pill-count\s*\{[^}]*transform:\s*translateY\(0\.5px\)/);
  assert.doesNotMatch(cssSource, /padding:\s*5\.5px 10px 6\.5px/);
  assert.doesNotMatch(cssSource, /padding-top:\s*9px !important;[\s\S]{0,60}padding-bottom:\s*7px !important/);
  assert.doesNotMatch(cssSource, /\.sg-command-visualizer-tab\s*\{[^}]*padding-top:\s*1px !important/);
  assert.doesNotMatch(deploymentSource, /padding:\s*"(4px 8px 2px|9px 10px 5px|7px 14px 5px|8px 14px 6px)"/);
  assert.doesNotMatch(playgroundSource, /padding:\s*"(4px 8px 2px|9px 10px 5px|7px 14px 5px|8px 14px 6px)"/);

  // 3. Universal @container sg-visualizer layout and modal isolation outside container-type ancestors
  assert.match(cssSource, /\.sg-visualizer-flow,\s*\.sg-specbundle,\s*\.sg-agentx,\s*\.sg-mamba-calc\s*\{[^}]*container:\s*sg-visualizer \/ inline-size;/);
  assert.match(cssSource, /@container sg-visualizer \(max-width:\s*605px\)/);
  assert.match(cssSource, /@container sg-visualizer \(max-width:\s*460px\)/);
  assert.match(cssSource, /@container sg-visualizer \(max-width:\s*260px\)/);
  assert.match(deploymentSource, /className="sg-visualizer-flow"/);
  assert.match(playgroundSource, /className="sg-visualizer-flow"/);

  // 4. Universal upward flip for all 3 custom dropdown menus + visible scrollbar allowlist
  const allowlistStart = cssSource.indexOf("/* Anything that scrolls must be listed here");
  const scrollAllowlist = cssSource.slice(allowlistStart, cssSource.indexOf("@supports", allowlistStart));
  for (const menuCls of [
    ".sg-command-select-menu",
    ".sgd-builder-select-menu",
    ".sgc-dir-mobile-select-menu",
  ]) {
    assert.ok(
      cssSource.includes(`${menuCls}[data-placement="top"]`),
      `${menuCls} must define [data-placement="top"] upward flip rules`,
    );
    assert.ok(
      scrollAllowlist.includes(menuCls),
      `${menuCls} must be included in the custom.css scrollbar allowlist`,
    );
  }
  for (const scrollCls of [".sg-modal-box", ".sgc-dir-options", ".sg-community-list", ".prose > div:has(> table)"]) {
    assert.ok(
      scrollAllowlist.includes(scrollCls),
      `${scrollCls} must be included in the custom.css scrollbar allowlist`,
    );
  }
  assert.match(deploymentSource, /data-placement=\{topologyPlaceTop \? "top" : "bottom"\}/);
  assert.match(playgroundSource, /data-placement=\{openSelectPlaceTop \? "top" : "bottom"\}/);
  assert.match(directorySource, /data-placement=\{mobileSelectPlaceTop \? "top" : "bottom"\}/);

  // 5. Universal sticky modal header/footer + ResizeObserver overflow gating + diff alignment
  assert.match(cssSource, /\.sg-command-visualizer \.sg-modal-box:not\(dialog\),[\s\S]{0,220}flex-direction:\s*column !important;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-scroll-wrap\[data-overflow-x="true"\] \.sg-bench-scroll\s*\{[^}]*padding-bottom:\s*6px;/);
  assert.match(deploymentSource, /const bindOverflowX =/);
  assert.match(deploymentSource, /ResizeObserver/);
  assert.match(playgroundSource, /boxShadow:\s*"inset 3px 0 0 #10b981"/);
  assert.doesNotMatch(playgroundSource, /borderLeft:\s*"3px solid #10b981"/);

  // 6. Universal prose tables, Community Light-mode <pre> contrast, PopularModels SVG chevrons, SpecBundle Copy, themed provider marks
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\)\s*\{[^}]*table-layout:\s*auto !important;/);
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\) thead th\s*\{[^}]*white-space:\s*normal !important;/);
  assert.doesNotMatch(cssSource, /img[^{]*cards\/logos[^{]*\{[^}]*background-color/);
  assert.match(directorySource, /src=\{mark\.dark && isDark \? mark\.dark : mark\.light\}/);
  assert.match(communitySrc, /<pre[\s\S]{0,200}color:\s*text/);
  assert.match(communitySrc, /className="sg-community-list"/);
  assert.match(communitySrc, /className="sg-checkbox-row"/);
  assert.match(communitySrc, /justifyContent:\s*"center"/);
  assert.match(communitySrc, /typeof n\[v\] === "number" \? n\[v\] : 0/);
  assert.doesNotMatch(communitySrc, /type="checkbox" style=\{\{ marginTop:/);
  assert.match(cssSource, /\.sg-checkbox-row > input\[type="checkbox"\]\s*\{[^}]*font:\s*inherit;[^}]*width:\s*0\.875rem;[^}]*height:\s*0\.875rem;[^}]*margin:\s*0\.08rem 0 0 !important;/);
  assert.doesNotMatch(popularSrc, /aria-label="Previous model"[^>]*>\s*\u2039/);
  assert.doesNotMatch(popularSrc, /aria-label="Next model"[^>]*>\s*\u203a/);
  assert.match(popularSrc, /aria-label="Previous model"[\s\S]{0,160}<svg\b/);
  assert.match(popularSrc, /aria-label="Next model"[\s\S]{0,160}<svg\b/);
  assert.match(specbundleSrc, /handleCopyCommand/);
  assert.match(specbundleSrc, /className="sg-command-action-btn"/);

  // 7. Round-2 cross-component gates: V5 16x16 icon grid, modal CSS zoom clamp, table/Base-UI scrollbars,
  // zero double focus rings, SpecBundle hover scoping, #navbar upward-flip clearance, and narrow zoom safety
  const indexMdx = readFileSync(new URL("index.mdx", root), "utf8");
  assert.match(indexMdx, /minmax\(min\(100%,\s*300px\),\s*1fr\)/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-modal-box:not\(dialog\),[\s\S]{0,220}max-height:\s*min\(85dvh,\s*calc\(100% - 24px - var\(--sg-dialog-inset, 0px\)\)\) !important;/);
  assert.match(cssSource, /:is\(\.code-block, \.code-group\) \.base-ui-disable-scrollbar\s*\{[^}]*scrollbar-width:\s*none !important;/);
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\) :is\(th, td\)\s*\{[^}]*min-width:\s*0 !important;/);
  assert.doesNotMatch(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\) thead th:nth-child/);
  assert.match(cssSource, /\.prose :not\(pre\) > code:not\(\[class\*="language-"\]\):not\(\.not-prose \*\)\s*\{[^}]*padding:\s*1px 4px;/);
  assert.match(cssSource, /\.sgc-model-card-link:focus-visible\s*\{\s*outline:\s*none;\s*\}/);
  assert.match(cssSource, /\.sg-specbundle label:has\(> input\[type="radio"\]:focus-visible\)/);
  assert.match(cssSource, /\.sg-specbundle label:has\(> input\[type="radio"\]\):not\(:has\(> input:checked\)\):not\(:has\(> input:disabled\)\):hover/);
  assert.match(cssSource, /\.sg-dep-stepper :where\(button, input\):focus-visible/);
  // The stepper is frameless (no outer card/border wrapping label + control).
  assert.match(cssSource, /\.sg-dep-stepper-field\s*\{\s*display:\s*inline-flex;(?:(?!border|background|padding)[^}])*\}/);
  assert.match(cssSource, /\.sg-dep-stepper\s*\{[^}]*height:\s*26px;/);
  assert.match(cssSource, /\.sg-dep-node-fields\s*\{[^}]*display:\s*flex;/);
  assert.match(cssSource, /#feedback-thumbs-up\.border-gray-500 > small,\s*#feedback-thumbs-down\.border-gray-500 > small\s*\{\s*font-weight:\s*600 !important;\s*\}/);
  assert.match(cssSource, /\.sg-command-visualizer:not\(\.sgd-command-builder\):not\(\.sg-agentx\) :where\(\.sg-command-visualizer-tab, \.sg-recipe-rating-btn\):focus-visible\s*\{[^}]*outline-offset:\s*-2px;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-wrap:has\(\.sg-pg-slider-input:focus-visible\) \.sg-pg-slider-thumb\s*\{[^}]*outline:\s*2px solid #C54E36;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-scroll-wrap::after,/);
  assert.match(cssSource, /::-webkit-scrollbar-corner\s*\{\s*background:\s*transparent;\s*\}/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-scroll-wrap::after\s*\{[^}]*bottom:\s*calc\(6px \+ var\(--sg-hbar-h,\s*0px\)\);/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-bench-table tbody th,\s*\.sg-command-visualizer \.sg-bench-table tbody td\s*\{\s*vertical-align:\s*baseline;\s*\}/);
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\) thead th\s*\{[^}]*vertical-align:\s*middle;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-row\[data-pg-control="slider"\]\s*\{\s*align-items:\s*center;\s*\}/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-modal-head\s*\{[^}]*padding:\s*15px 20px !important;/);
  assert.match(cssSource, /#feedback-thumbs-up,\s*#feedback-thumbs-down\s*\{[^}]*min-width:\s*84px;/);
  assert.match(cssSource, /#feedback-thumbs-up > svg\s*\{\s*translate:\s*0 1px;\s*\}/);
  assert.match(cssSource, /#feedback-thumbs-down > svg\s*\{\s*translate:\s*0 -0\.25px;\s*\}/);
  assert.match(deploymentSource, /M5\.25 8\.244C5\.25 7\.764/);
  assert.match(deploymentSource, /M5\.25 9\.756C5\.25 10\.236/);
  assert.match(communitySrc, /M5\.25 8\.244C5\.25 7\.764/);
  assert.match(communitySrc, /M5\.25 9\.756C5\.25 10\.236/);
  assert.match(specbundleSrc, /data-copy-failed=/);
  assert.match(specbundleSrc, /execCommand\('copy'\)/);
  assert.match(cssSource, /\.sgc-dir-options\[data-placement="top"\]/);
  assert.match(deploymentSource, /getElementById\("navbar"\)/);
  assert.match(playgroundSource, /getElementById\("navbar"\)/);
  assert.match(directorySource, /getElementById\("navbar"\)/);
  assert.match(deploymentSource, /window\.addEventListener\("resize", onResize\)/);
  assert.match(playgroundSource, /window\.addEventListener\("resize", onResize\)/);
  assert.match(directorySource, /window\.addEventListener\("resize", onResize\)/);
  assert.match(communitySrc, /gridTemplateColumns:\s*"minmax\(0, 1fr\)"/);
  assert.match(communitySrc, /className="sg-community-btn"/);
  assert.match(communitySrc, /M8\.5 2\.75H4\.75a2 2 0 0 0-2 2v6\.5a2 2 0 0 0 2 2H8\.5/);
  assert.match(playgroundSource, /M9\.95 2\.75h3\.3v3\.3/);
  assert.match(deploymentSource, /<rect x="2\.75" y="5\.5" width="7\.75" height="7\.75" rx="1\.85" \/>/);
  assert.match(playgroundSource, /<rect x="2\.75" y="5\.5" width="7\.75" height="7\.75" rx="1\.85" \/>/);
  assert.match(agentxSrc, /M4\.92 6\.62 3\.42 8\.13A3\.15 3\.15/);
  assert.match(cssSource, /text-box-trim:\s*trim-both/);
  assert.match(cssSource, /text-box-edge:\s*cap alphabetic/);
  for (const calcFile of mambaFiles) {
    const calcSrc = readFileSync(new URL(calcFile, root), "utf8");
    assert.match(calcSrc, /whiteSpace:\s*"normal"/, `${calcFile} chipStyle must wrap at narrow zoom/font scales`);
    assert.match(calcSrc, /viewBox="0 0 16 16"/, `${calcFile} copy icons must use unified V5 16x16 grid`);
    assert.match(calcSrc, /role="alert"/, `${calcFile} validation errors must expose role="alert"`);
  }

  // 8. Round-4 site-wide gates: Base-UI scrollbar visibility, raw HTML table full width & code wrap,
  // trimmed ellipsis descender guard, Playground crash guard, focus rings, ARIA combobox/tablist semantics,
  // Home GitHub button hygiene, and WCAG AA brand palette.
  assert.match(cssSource, /:is\(\.code-block, \.code-group\) \[data-component-part="scroll-area-scrollbar"\]:is\(\[data-has-overflow-x\], \[data-has-overflow-y\]\)\s*\{\s*opacity:\s*1;/);
  // Swipes that start on the overlay bar must reach the page, because Base UI sets touch-action: none on it.
  assert.match(cssSource, /@media \(hover: none\), \(pointer: coarse\)\s*\{[\s\S]{0,200}\[data-component-part="scroll-area-scrollbar"\]\s*\{\s*pointer-events:\s*none !important;/);
  // Resting pills keep 3:1 against the darkest Light surface and the lightest Dark surface that scroll.
  const [lightRest, darkRest] = [...cssSource.matchAll(/--sg-sb-thumb: rgba\((\d+), \d+, \d+, ([\d.]+)\)/g)].map((m) => [Number(m[1]), Number(m[2])]);
  const luminance = (v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4);
  for (const [[ink, alpha], surface] of [[lightRest, 0xfa], [darkRest, 0x2c]]) {
    const pair = [luminance(ink * alpha + surface * (1 - alpha)), luminance(surface)].sort((a, b) => b - a);
    assert.ok((pair[0] + 0.05) / (pair[1] + 0.05) >= 3, `scrollbar thumb below 3:1 on gray ${surface}`);
  }
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\) :is\(th, td\) code\s*\{[^}]*overflow-wrap:\s*break-word;[^}]*white-space:\s*inherit;/);
  assert.match(cssSource, /@media \(max-width: 640px\)\s*\{\s*\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\) :is\(th, td\) code\s*\{[^}]*overflow-wrap:\s*anywhere !important;[^}]*white-space:\s*normal !important;/);
  assert.match(cssSource, /\.prose :where\(p, li, strong, em, a\):not\(\.not-prose \*\)\s*\{[^}]*overflow-wrap:\s*break-word;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-value,[\s\S]{0,160}padding-block:\s*4px;\s*margin-block:\s*-4px;/);
  assert.match(cssSource, /\.sg-community-notes :where\(button, a\):focus-visible/);
  assert.match(cssSource, /\.sg-popular-models :where\(a, button\):focus-visible/);
  assert.match(cssSource, /\.callout \.prose > :is\(ul, ol\):first-child/);
  assert.match(cssSource, /\.callout \.prose li::marker\s*\{\s*color:\s*currentColor !important;\s*\}/);
  assert.match(playgroundSource, /deltas\[axisId\] !== undefined \? deltas\[axisId\] : handler\.initState\(fc, base\)/);
  assert.match(playgroundSource, /aria-controls=\{isOpen \? menuId : undefined\}/);
  assert.match(deploymentSource, /aria-controls=\{isOpen \? menuId : undefined\}/);
  assert.match(directorySource, /aria-controls=\{mobileSelectOpen \? "sgc-dir-mobile-menu" : undefined\}/);
  assert.match(popularSrc, /role="region"/);
  assert.match(popularSrc, /minWidth:\s*"24px",\s*minHeight:\s*"24px"/);
  assert.doesNotMatch(indexMdx, /buttons\.github\.io\/buttons\.js/);
  assert.match(indexMdx, /sg-home-gh-row/);
  assert.match(indexMdx, /strokeWidth="1\.15"[\s\S]{0,120}M7\.53 2\.72/);
  assert.match(indexMdx, /strokeWidth="1\.15"[\s\S]{0,120}M4\.45 2\.75/);
  assert.match(popularSrc, /width="12" height="12" viewBox="0 0 16 16"[\s\S]{0,220}M9\.75 4\.25 6 8l3\.75 3\.75/);
  assert.match(communitySrc, /width="14" height="14" viewBox="0 0 24 24" fill="currentColor"/);
  const specBundleSupported = readFileSync(new URL("cookbook/specbundle/supported_models.mdx", root), "utf8");
  assert.doesNotMatch(specBundleSupported, /\u{1F917}/u);
  assert.equal((specBundleSupported.match(/className="sg-hf-link"/g) || []).length, 15);
  assert.doesNotMatch(specBundleSupported, /<img\b/);
  const hfSvg = readFileSync(new URL("images/huggingface-logo.svg", root), "utf8");
  assert.ok(hfSvg.includes("<svg"));
  assert.doesNotMatch(hfSvg, /fill="white"/);
  assert.match(cssSource, /\.prose a\.sg-hf-link::before\s*\{[^}]*url\("\/images\/huggingface-logo\.svg"\)/);
  assert.doesNotMatch(deploymentSource, /textUnderlineOffset:\s*"2px"/);
  assert.doesNotMatch(playgroundSource, /textUnderlineOffset:\s*"2px"/);
  assert.doesNotMatch(agentxSrc, /textUnderlineOffset:\s*"2px"/);
  assert.doesNotMatch(cssSource, /text-underline-offset:\s*2px/);
  assert.match(deploymentSource, /Jump to the Agentic Long-Context\{" "\}\s*<span style=\{\{ whiteSpace: "nowrap" \}\}>\s*section/);
  assert.match(cssSource, /#page-context-menu > #page-context-menu-button\s*\{[^}]*display:\s*inline-flex !important;[^}]*align-items:\s*center !important;[^}]*height:\s*34px !important;[^}]*border-top-left-radius:\s*12px !important;/);
  assert.match(cssSource, /#page-context-menu > button:not\(#page-context-menu-button\)\s*\{[^}]*height:\s*34px !important;[^}]*border-top-right-radius:\s*12px !important;/);

  // 9. Round-5 cross-domain gates: server_arguments CI coverage parity, unique Playground tabpanel ID,
  // PD Unified/Decode logic, ARIA landmarks, Home noZoom, responsive table layout, WCAG AA/AAA tokens,
  // SpecBundle alignment/nowrap, and popular-models platform parity.
  const serverArgsMdx = readFileSync(new URL("docs/advanced_features/server_arguments.mdx", root), "utf8");
  assert.doesNotMatch(serverArgsMdx, /<code>\{"--/);
  assert.equal((playgroundSource.match(/id=\{`\$\{DEPLOYMENT_COMPONENT_ID\}-pg-panel`\}/g) || []).length, 1);
  assert.match(playgroundSource, /const pgPdRole = pdMode === "prefill" \|\| pdMode === "decode"/);
  assert.match(playgroundSource, /effectivePdServePort/);
  assert.doesNotMatch(deploymentSource, /sgd-builder-scope-tabs/);
  assert.match(deploymentSource, /VENDOR_ORDER = \[/);
  assert.match(specbundleSrc, /id="sg-sb-mode-title"/);
  assert.match(specbundleSrc, /role="radiogroup"\s+aria-labelledby="sg-sb-mode-title"/);
  assert.equal((indexMdx.match(/<img\s+noZoom\b/g) || []).length, 6);
  assert.equal((specBundleSupported.match(/<col style=\{\{width: "65\.0%"\}\} \/>/g) || []).length, 7);
  assert.equal((specBundleSupported.match(/<col style=\{\{width: "35\.0%"\}\} \/>/g) || []).length, 7);
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\):not\(\[data-table-wrapper\] table\):not\(:has\(tr > :nth-child\(3\)\)\)\s*\{[^}]*table-layout:\s*fixed !important;/);
  assert.match(cssSource, /\.prose table:not\(\.sg-bench-table\):not\(\.not-prose table\):has\(tr > :nth-child\(3\)\) col\s*\{\s*width:\s*auto !important;\s*\}/);
  assert.match(cssSource, /\.prose \.sg-muted-note\s*\{[^}]*color:\s*#525252;/);
  assert.match(cssSource, /\.sgc-pill-count\s*\{[^}]*color:\s*#595959;/);
  assert.match(cssSource, /\.sg-status-ok\s*\{\s*color:\s*#166534;\s*\}/);
  assert.match(cssSource, /\.sg-status-tbd\s*\{\s*color:\s*#854d0e;\s*\}/);
  assert.match(cssSource, /\.prose a\.sg-hf-link\s*\{[^}]*white-space:\s*nowrap;/);
  assert.match(cssSource, /\.sg-mamba-calc code\s*\{[^}]*padding-block:\s*3px !important;/);
  assert.match(cssSource, /\.sg-dep-topology-inputs\s*\{[^}]*flex-wrap:\s*wrap;/);
  assert.match(cssSource, /\.sg-command-visualizer\.sg-specbundle :not\(\.sg-checkbox-row\) > input\[type="checkbox"\]\s*\{[^}]*margin:\s*0 !important;/);
  assert.doesNotMatch(cssSource, /input:not\(\[type="checkbox"\]\):not\(\[type="radio"\]\):not\(\[type="range"\]\)/);
  assert.match(cssSource, /#content-container\s*\{[^}]*container-type:\s*inline-size;[^}]*container-name:\s*sg-content-shell;/);
  assert.match(cssSource, /@container sg-content-shell \(max-width: 60rem\)\s*\{\s*#content-side-layout\s*\{\s*display:\s*none !important;\s*\}/);
  assert.match(cssSource, /\.sg-dep-stepper button::after\s*\{[^}]*inset:\s*-5px;/);
  assert.equal((cssSource.match(/\.sg-command-visualizer \.sg-pg-cmd-title\s*\{\s*display:\s*flex;\s*flex-direction:\s*row;\s*justify-content:\s*flex-start;\s*align-items:\s*baseline;\s*min-height:\s*0;/g) || []).length, 2);
  for (const cls of [".sg-st-ok", ".sg-st-no", ".sg-st-warn", ".sg-st-wip"]) {
    assert.ok(cssSource.includes(`${cls}::before`), `custom.css missing ${cls}::before custom SVG mask`);
  }
  for (const matrixRel of [
    "docs/advanced_features/attention_backend.mdx",
    "docs/advanced_features/activation_monitors.mdx",
    "docs/advanced_features/deterministic_inference.mdx",
    "docs/advanced_features/dp_dpa_router_guide.mdx",
    "docs/hardware-platforms/ascend-npus/reference/support_models.mdx",
    "docs/hardware-platforms/tpu.mdx",
    "docs/sglang-diffusion/attention_backends.mdx",
  ]) {
    const src = readFileSync(new URL(matrixRel, root), "utf8");
    assert.doesNotMatch(src, /[✅❌🚧⚠]/, `${matrixRel} must use custom .sg-st icons instead of raw status emojis`);
    assert.match(src, /className="sg-st sg-st-/, `${matrixRel} must render custom .sg-st status icons`);
  }
  const popularModelsCfg = readFileSync(new URL("src/snippets/configs/popular-models.jsx", root), "utf8");
  for (const expectedTag of ['"14 platforms"', '"5 platforms"', '"13 platforms"', '"7 platforms"', '"9 platforms"', '"10 platforms"', '"23 platforms"']) {
    assert.ok(popularModelsCfg.includes(expectedTag), `popular-models.jsx missing ${expectedTag}`);
  }
  const customJs = readFileSync(new URL("custom.js", root), "utf8");
  assert.match(customJs, /feedback-toolbar/);
  assert.match(customJs, /sgBarHidden/);
  assert.match(customJs, /mintlify:navigate/);
  assert.match(customJs, /Close navigation/);
  assert.match(cssSource, /\[data-assistant-bar\]\[data-sg-bar-hidden="true"\]/);

  // 10. Touch and iOS Safari gates.
  // A hover style outside a hover-capable media query sticks after a tap on iOS.
  const ctxStack = [];
  const stickyHover = [];
  const strippedCss = cssSource
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*(?:--|-webkit-)?[a-z][a-z0-9-]*\s*:[^\n{}]+$/gm, "");
  for (const [, rawPrelude, brace] of strippedCss.matchAll(/([^{}]*)([{}])/g)) {
    if (brace === "}") {
      ctxStack.pop();
      continue;
    }
    const rule = rawPrelude.trim().replace(/\s+/g, " ");
    if (/:hover/.test(rule) && !ctxStack.some((c) => /hover: hover/.test(c))) stickyHover.push(rule);
    ctxStack.push(rule);
  }
  const passiveHover = /scrollbar|sgc-tag-more-wrap|feedback-thumbs|cursor-col-resize|mintlify\.com|\.sgc-pill:active|a\.link:not\(/;
  assert.deepEqual(stickyHover.filter((rule) => !passiveHover.test(rule)), []);
  assert.match(cssSource, /@media \(hover: none\)\s*\{\s*\.sgc-tag-more-pop-wrap\s*\{\s*display:\s*none\b/);
  // iOS resolves vh against the viewport without toolbars.
  for (const [, value] of cssSource.matchAll(/(?:min-|max-)?height:\s*([^\n{}]*\d)vh\b/g)) {
    assert.ok(cssSource.includes(`${value}svh`), `${value}vh has no svh override`);
  }
  assert.match(cssSource, /#chat-assistant-sheet\s*\{\s*max-height:\s*calc\(100% \+ var\(--bleed, 0px\) - max\(0\.75rem, env\(safe-area-inset-top, 0px\)\)\)/);
  assert.match(cssSource, /\[data-assistant-bar\] \.chat-assistant-send-button:disabled\s*\{\s*pointer-events:\s*none\b/);
  assert.match(customJs, /visualViewport/);
  assert.match(customJs, /barHeight = Math\.max\(barHeight, window\.innerHeight\)/);
  // Every Home card links to one page and holds no nested link.
  const homeCards = [...indexMdx.matchAll(/<Card\b([^>]*)>([\s\S]*?)<\/Card>/g)];
  assert.ok(homeCards.length >= 4);
  for (const [, attrs, body] of homeCards) {
    assert.ok(attrs.includes('href="/') || attrs.includes('href="https://'), `Card missing href: ${attrs}`);
    assert.doesNotMatch(body, /<a\b|\]\(/);
  }
  // Command panes share the Mintlify code face.
  for (const src of [deploymentSource, playgroundSource, specbundleSrc, agentxSrc]) {
    assert.doesNotMatch(src, /Menlo|Courier/);
  }
  // R2 mobile, tablet, and Safari layout and prebuffer invariants.
  assert.match(cssSource, /\.sg-command-visualizer,\s*\.sg-community-notes\s*\{\s*--font-weight-body-custom:\s*initial\b/);
  assert.match(cssSource, /\.sg-dep-blocked-note\s*\{\s*grid-column:\s*1 \/ -1\b/);
  assert.match(cssSource, /body\[style\*="position: fixed"\]\[style\*="overflow: hidden"\]\s*\{\s*overflow:\s*visible !important\b/);
  assert.match(cssSource, /#mobile-nav\s*\{\s*width:\s*calc\(min\(22rem, 100vw - 4rem\) \+ var\(--bleed, 0px\)\) !important\b/);
  assert.match(cssSource, /@media \(max-width: 639\.98px\), \(max-height: 480px\) and \(pointer: coarse\)\s*\{\s*html:has\(#assistant-entry-mobile\) \[data-assistant-bar\]\s*\{\s*display:\s*none !important\b/);
  assert.match(cssSource, /#assistant-entry-mobile > svg\s*\{\s*color:\s*var\(--sgm-tint\)/);
  assert.match(cssSource, /@starting-style\s*\{\s*#chat-assistant-sheet\[role="dialog"\]\s*\{\s*opacity:\s*0 !important\b/);
  assert.match(cssSource, /@media \(max-width: 1023\.98px\)\s*\{\s*#body-content\s*\{\s*display:\s*flex !important\b/);
  assert.match(cssSource, /#mobile-nav li :is\(a, button\)\s*\{\s*min-height:\s*44px/);
  assert.match(cssSource, /\.sgd-ar-builder \.sg-modal-body > \*\s*\{\s*flex:\s*0 0 auto !important;/);
  assert.match(cssSource, /\.sg-num-roll\s*\{[^}]*grid-area:\s*1 \/ 2 \/ 2 \/ 3;/);
  assert.match(cssSource, /:is\(\.sg-command-select-menu, \.sgd-builder-select-menu, \.sgc-dir-mobile-select-menu, \.sgc-dir-sort-menu\)\s*\{[^}]*transform-origin:\s*left top;/);
  assert.match(deploymentSource, /onMouseUp=\{\(event\) => event\.preventDefault\(\)\}/);
  assert.match(deploymentSource, /const cancelExit = \(el\) =>/);
  assert.match(deploymentSource, /const armRoll = \(event, identity, trend\) =>/);
  assert.match(deploymentSource, /const validResourceValues = \(key, selection\) =>/);
  assert.doesNotMatch(cssSource, /#navigation-items a\.text-primary\s*\{\s*box-shadow:\s*inset 3px 0/);
  assert.doesNotMatch(cssSource, /\.sgc-provider-order\s*\{[^}]*font-family:\s*var\(--font-family-headings-custom/);
  assert.match(cssSource, /\.sg-pop-slot\[data-variant="hero"\]/);
  assert.match(cssSource, /\.sg-dep-stepper button\s*\{[^}]*width:\s*28px/);
  assert.match(cssSource, /\.sgc-provider-name\s*\{\s*display:\s*flex[^}]*flex:\s*1 1 auto/);
  assert.match(cssSource, /#chat-assistant-sheet\[role="dialog"\]\s*\{[^}]*transition:\s*opacity 180ms ease !important/);
  assert.match(cssSource, /BEGIN GENERATED: provider-eyebrows/);
  assert.match(cssSource, /\/cookbook\/autoregressive\/IBM\/Granite-4\.2/);
  assert.match(cssSource, /\/cookbook\/autoregressive\/ThinkingMachines\/Inkling/);
  assert.match(customJs, /BEGIN GENERATED: provider-mark-urls/);
  assert.match(customJs, /prebufferProviderMarks/);
  assert.match(customJs, /DIFFUSION_LOGO_PAIR/);
  assert.match(customJs, /#navbar button, #sidebar button, #mobile-nav button/);
  const diffusionLogoSrc = readFileSync(new URL("src/snippets/diffusion/logo.jsx", root), "utf8");
  assert.match(diffusionLogoSrc, /aspectRatio:\s*"800 \/ 190"/);
  assert.match(diffusionLogoSrc, /decoding="sync"/);
});

test("ModelDirectory fills the tag row, steps long lists, and sorts providers", () => {
  const labels = (items) => items.map((item) => item.label);
  const tags = (...names) => names.map((label) => ({ key: label, label }));
  // Rendered tag widths. The row is 233px wide in a 1280px window and 286px in a 1440px window.
  const rendered = { VLM: 37.9, MLLM: 45.4, "Video Understanding": 118.8, MoE: 38, Reasoning: 65.6, "Tool Calling": 73.6 };
  const glmTags = tags("VLM", "MLLM", "Video Understanding", "MoE", "Reasoning", "Tool Calling");
  const packGlm = (budget) => packSingleRowTags(glmTags, budget, (label) => rendered[label] || 28.3);
  assert.deepEqual(labels(packGlm(233).visible), ["VLM", "MLLM", "MoE", "Reasoning"]);
  assert.deepEqual(labels(packGlm(233).hidden), ["Video Understanding", "Tool Calling"]);
  assert.deepEqual(labels(packGlm(286).visible), ["VLM", "MLLM", "Video Understanding", "MoE"]);
  assert.equal(packGlm(286).hidden.length, 2);
  // A full row needs no chip, so no space is held for one.
  const unit = (label) => (label.startsWith("+") ? 30 : 40);
  assert.equal(packSingleRowTags(tags("A", "B", "C"), 128, unit).hidden.length, 0);
  assert.deepEqual(labels(packSingleRowTags(tags("A", "B", "C"), 127, unit).visible), ["A", "B"]);
  // The row and its chip never pass the budget, and both lists keep the priority order.
  const names = ["Alpha", "Longest Capability Label", "Beta", "Another Long Label", "Ce", "Delta", "E"];
  const width = (label) => label.length * 7 + 16;
  for (let budget = 90; budget < 520; budget += 7) {
    const { visible, hidden } = packSingleRowTags(tags(...names), budget, width);
    assert.equal(visible.length + hidden.length, names.length);
    for (const list of [labels(visible), labels(hidden)]) {
      assert.deepEqual(list, names.filter((name) => list.includes(name)));
    }
    const chip = hidden.length ? 4 + width(`+${hidden.length}`) : 0;
    const used = visible.reduce((sum, item) => sum + width(item.label), 0) + 4 * (visible.length - 1) + chip;
    assert.ok(used <= budget, `${used} > ${budget}`);
  }

  const stops = (total) => {
    const seen = [24];
    while (seen.at(-1) < total) seen.push(nextVisibleLimit(seen.at(-1), total));
    return seen;
  };
  assert.deepEqual(stops(147), [24, 48, 84, 147]);
  assert.deepEqual(stops(72), [24, 48, 72]);
  assert.deepEqual(stops(25), [24, 25]);
  assert.deepEqual(stops(300), [24, 48, 84, 132, 192, 264, 300]);
  for (let total = 25; total < 700; total += 1) {
    const seen = stops(total);
    assert.equal(seen.at(-1), total);
    assert.ok(seen.slice(0, -1).every((stop) => stop % 12 === 0));
    // Only a list that starts within 18 cards of the end can finish on a short step.
    assert.ok(seen.length === 2 || total - seen.at(-2) > 18, `${total}: ${seen}`);
  }

  const providers = [
    { name: "Beta", count: 2, updated: "2026-12-01" },
    { name: "Gamma", count: 9, updated: "2026-10-01" },
    { name: "Alpha", count: 2, updated: "2026-12-20" },
    { name: "Delta", count: 5, updated: "2026-12-01" },
  ];
  const order = (key) => sortProviders(providers, key).map((p) => p.name).join(" ");
  assert.equal(order("recipes"), "Gamma Delta Alpha Beta");
  assert.equal(order("recent"), "Alpha Delta Beta Gamma");
  assert.equal(order("name"), "Alpha Beta Delta Gamma");
  assert.equal(providers[0].name, "Beta", "sorting must not reorder its input");
});

test("ModelDirectory loads one artwork per mark and leads the provider view with a back button", () => {
  const renderMark = directorySource.slice(directorySource.indexOf("const renderMark ="), directorySource.indexOf("const showProviderShelf ="));
  assert.equal(renderMark.match(/<img\b/g).length, 1);
  assert.match(renderMark, /src=\{mark\.dark && isDark \? mark\.dark : mark\.light\}/);
  assert.match(directorySource, /renderMark\(m\.vendor, \{ lazy: true \}\)/);
  assert.match(directorySource, /setTimeout\(reveal, 120\)/);
  assert.doesNotMatch(directorySource, /renderMark\(provider\)/);
  assert.match(directorySource, /className="sgc-dir-link sgc-dir-back" onClick=\{backToProviders\}/);
  // The menu radius less its border and padding leaves 3px for the options.
  assert.match(cssSource, /\.sgc-dir-sort\s*\{[^}]*align-self:\s*center;/);
  assert.match(cssSource, /\.sgc-dir-head:has\(> \.sgc-dir-sort\)\s*\{\s*align-items:\s*center;/);
  assert.match(cssSource, /\.sgc-dir-head-title\s*\{[^}]*align-items:\s*baseline;/);
  assert.match(cssSource, /\.sgc-dir-sort-heading\s*\{/);
  assert.match(directorySource, /id="sgc-dir-sort-heading"[^>]*>\s*Sort By\s*</);
  assert.match(directorySource, /\{\s*value:\s*"name",\s*label:\s*"Name"\s*\}/);
  assert.match(directorySource, /className="sgc-dir-sort-icon"/);
  assert.match(cssSource, /\.sgc-dir-sort-menu\s*\{[^}]*padding:\s*4px;[^}]*border:\s*1px[^}]*border-radius:\s*var\(--sg-radius-inner\);/);
  assert.match(cssSource, /\.sgc-dir-sort-option\s*\{[^}]*border-radius:\s*3px;/);
});

test("Playground shares the Deployment action row and recipe rating", () => {
  for (const key of ["iconRow", "ratingGroup", "ratingDivider", "commandHeader", "commandFooter", "mtpWarn"]) {
    assert.deepEqual(pgStyles[key], depStyles[key], key);
  }
  for (const args of [["up", true, false], ["down", true, false], ["up", false, false]]) {
    assert.deepEqual(pgStyles.ratingButton(...args), depStyles.ratingButton(...args));
  }
  assert.equal(pgStyles.iconRow.gridAutoFlow, "column");
  assert.equal(pgStyles.iconRow.gridAutoColumns, "1fr");
  // The narrow layouts override the base row, so they must come after it.
  const row = ".sg-command-visualizer .sg-cmd-head-actions {";
  const base = cssSource.indexOf(row);
  assert.match(cssSource.slice(base, base + 160), /display:\s*inline-grid;\s*grid-auto-flow:\s*column;\s*grid-auto-columns:\s*1fr;/);
  assert.ok(cssSource.indexOf(`  ${row}\n    display: grid !important`) > base);

  // Deployment is the only client of the rating service. Both rows carry the same markup.
  assert.doesNotMatch(playgroundSource, /cookbook-ratings/);
  const bar = (source, guard) => {
    const start = source.indexOf(guard);
    assert.ok(start >= 0, guard);
    return source.slice(start + guard.length, source.indexOf("{renderUiIcon(\"down\", 14)}", start)).replace(/\s+/g, " ");
  };
  assert.equal(bar(playgroundSource, "{showRecipeRating && ("), bar(deploymentSource, "{recipeId && ratingAvailable && ("));
  for (const event of ["sglang-recipe-rating-updated", "sglang-recipe-rating-vote"]) {
    assert.ok(playgroundSource.includes(event) && deploymentSource.includes(event), event);
  }
});

test("Every warning triangle uses the command card artwork", () => {
  const triangle = "M6.75 3.6a1.42 1.42 0 0 1 2.5 0l4.2 7.65a1.42 1.42 0 0 1-1.25 2.15H3.8a1.42 1.42 0 0 1-1.25-2.15l4.2-7.65Z";
  assert.ok(deploymentSource.includes(triangle));
  const block = (selector) => cssSource.slice(cssSource.indexOf(selector), cssSource.indexOf("}", cssSource.indexOf(selector)));
  assert.ok(cssSource.slice(cssSource.indexOf("--sg-icon-warning:")).split("\n")[0].includes(triangle));
  assert.equal(block(".sg-st-warn::before {").split(triangle).length, 3);
  const icon = '.callout[data-callout-type="warning"] [data-component-part="callout-icon"]';
  assert.match(block(`${icon}::before {`), /[^-]mask:\s*var\(--sg-icon-warning\)/);
  assert.match(block(`${icon} > svg {`), /display:\s*none/);
  const pages = readdirSync(root, { recursive: true }).filter((path) => path.endsWith(".mdx"));
  for (const page of pages) {
    assert.doesNotMatch(readFileSync(new URL(page, root), "utf8"), /^> ?\[!(WARNING|CAUTION|DANGER)\]/m, page);
  }
});

test("custom.js warms active-theme marks four at a time and the Diffusion logo only on intent", async () => {
  const customJs = readFileSync(new URL("custom.js", root), "utf8");
  const block = customJs.slice(customJs.indexOf("  const PROVIDER_MARKS ="), customJs.lastIndexOf("})()"));
  const visit = (pathname, dark) => {
    const listeners = {};
    const timers = [];
    const images = [];
    class Image {
      set src(url) {
        this.url = url;
        images.push(this);
      }
    }
    const document = {
      readyState: "complete",
      head: { appendChild() {} },
      documentElement: { classList: { contains: () => dark }, getAttribute: () => null },
      addEventListener: (type, fn) => (listeners[type] = fn),
    };
    const window = { location: { pathname }, requestIdleCallback: (fn) => fn(), addEventListener() {} };
    new Function("window", "document", "navigator", "Image", "setTimeout", block)(
      window, document, {}, Image, (fn, ms) => timers.push([fn, ms]),
    );
    const settle = async () => {
      let peak = 0;
      for (let done = 0; done < images.length; done += 1) {
        peak = Math.max(peak, images.length - done);
        images[done].onload();
        await new Promise((resolve) => setImmediate(resolve));
      }
      return peak;
    };
    const point = (href, text = "") =>
      listeners.pointerover({ target: { closest: () => ({ getAttribute: () => href, textContent: text }) } });
    return { images, timers, settle, point, urls: () => images.map((img) => img.url) };
  };

  for (const dark of [false, true]) {
    const page = visit("/cookbook/autoregressive/GLM/GLM-5.3", dark);
    assert.equal(page.images.length, 4);
    assert.equal(await page.settle(), 4);
    const urls = page.urls();
    assert.ok(urls.length > 40);
    assert.equal(new Set(urls).size, urls.length);
    assert.ok(urls.every((url) => !url.includes(dark ? "-light." : "-dark.") && url.startsWith("/cards/")));
  }

  const overview = visit("/cookbook/diffusion/intro", false);
  assert.equal(overview.images.length, 0);
  assert.equal(overview.timers.length, 1);
  assert.ok(overview.timers[0][1] >= 1000);

  overview.point("/cookbook/browse/by-modality");
  assert.equal(overview.images.length, 0);
  overview.point(null, "Autoregressive Models");
  await overview.settle();
  assert.ok(overview.images.length > 30 && overview.urls().every((url) => url.startsWith("/cards/")));
  overview.point("/docs/sglang-diffusion/overview");
  await overview.settle();
  assert.ok(overview.urls().some((url) => url.endsWith("/sglang-diffusion/logo.svg")));
  assert.ok(!overview.urls().some((url) => url.endsWith("logo-dark.svg")));
});

test("AgentX balances its deployment options and spreads the process tabs", () => {
  assert.match(agentxSource, />Ordered from low latency to high throughput\.</);
  assert.match(cssSource, /\.sg-agentx \.sg-agentx-deploy-grid\s*\{[^}]*grid-template-columns:\s*repeat\(auto-fit,[^}]*align-items:\s*stretch;/);
  assert.match(cssSource, /\.sg-agentx-deploy-grid\[data-long="true"\]\s*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\);/);
  assert.match(cssSource, /\n\.sg-agentx \.sg-agentx-tabs \[role="tab"\]\s*\{[^}]*flex:\s*1 0 0%;[^}]*min-width:\s*max-content;/);
  assert.match(cssSource, /\n\.sg-agentx \.sg-agentx-tabs\s*\{[^}]*overflow-x:\s*auto;/);
});

// The top-level rules of one selector list, and the custom properties they set.
const cssBlock = (selector) => {
  const at = cssSource.indexOf(`\n${selector} {`);
  assert.ok(at >= 0, `custom.css has no top-level ${selector}`);
  return cssSource.slice(at, cssSource.indexOf("\n}", at));
};
const themeTokens = (() => {
  const at = cssSource.indexOf("/* Shared by the Deployment, Playground, AgentX, and directory components.");
  assert.ok(at >= 0);
  const read = (from) => Object.fromEntries(
    [...cssSource.slice(from, cssSource.indexOf("\n}", from)).matchAll(/(--sg-[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2]]),
  );
  const light = read(at);
  return { light, dark: { ...light, ...read(cssSource.indexOf('\n:is(html.dark, [data-theme="dark"]) {', at)) } };
})();
const rgba = (value) => {
  if (value.startsWith("#")) return [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16)).concat(1);
  const [r, g, b, a = 1] = value.match(/[\d.]+/g).map(Number);
  return [r, g, b, a];
};
const contrast = (ink, ...layers) => {
  const back = layers.map(rgba).reduceRight((base, [r, g, b, a]) => [r, g, b].map((c, i) => c * a + base[i] * (1 - a)), [255, 255, 255]);
  const lum = (rgb) => rgb.slice(0, 3)
    .map((c) => (c / 255 <= 0.04045 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4))
    .reduce((sum, c, i) => sum + c * [0.2126, 0.7152, 0.0722][i], 0);
  const [hi, lo] = [lum(rgba(ink)), lum(back)].sort((a, b) => b - a);
  return (hi + 0.05) / (lo + 0.05);
};

test("command cards paint in the reader's theme on the first frame and keep AA contrast", () => {
  for (const [name, source] of Object.entries(commandCards)) {
    assert.doesNotMatch(source, /\bisDark\b|useIsDark/, `${name} picks a color after mount`);
    assert.match(source, /var\(--sg-surface\)/, name);
    const used = [...source.matchAll(/var\((--sg-[\w-]+)\)/g)].map((m) => m[1]);
    const missing = [...new Set(used)].filter((token) => !cssSource.includes(`${token}:`));
    assert.deepEqual(missing, [], `${name} reads a token that custom.css never sets`);
  }
  for (const [theme, t] of Object.entries(themeTokens)) {
    const pairs = [
      ["--sg-ink", "--sg-surface"], ["--sg-muted", "--sg-surface"], ["--sg-muted", "--sg-bar"], ["--sg-muted", "--sg-well"],
      ["--sg-muted", "--sg-fill"], ["--sg-warn-ink", "--sg-warn-bg"], ["--sg-err-ink", "--sg-err-bg"], ["--sg-ok-ink", "--sg-ok-bg"],
      ["--sg-wip-ink", "--sg-wip-bg"], ["--sg-down-ink", "--sg-down-bg"], ["--sg-accent-ink", "--sg-accent-bg"],
    ];
    for (const [ink, back] of pairs) {
      const ratio = contrast(t[ink], t[back], t["--sg-surface"]);
      assert.ok(ratio >= 4.5, `${theme} ${ink} on ${back} is ${ratio.toFixed(2)}`);
    }
  }
  assert.notEqual(themeTokens.dark["--sg-surface"], themeTokens.light["--sg-surface"]);
});

test("widgets share one type scale, radius scale, label column, badge, select, and tag chip", () => {
  const t = themeTokens.light;
  assert.deepEqual(["xs", "sm", "md", "base", "lg"].map((k) => t[`--sg-text-${k}`]), ["11px", "12px", "13px", "14px", "16px"]);
  assert.deepEqual(["control", "inner", "card", "surface"].map((k) => t[`--sg-radius-${k}`]), ["6px", "8px", "10px", "16px"]);
  assert.equal(t["--sg-label-col"], "130px");
  assert.equal(t["--sg-label-gap"], "12px");

  for (const [name, source] of [...Object.entries(commandCards), ["ModelDirectory", directorySource]]) {
    const sizes = [...source.matchAll(/fontSize:\s*"([\d.]+)px"/g)].map((m) => Number(m[1]));
    assert.deepEqual(sizes.filter((px) => ![11, 12, 13, 14, 16].includes(px)), [], `${name} has a size off the scale`);
  }
  // Decorative glyphs aside, no rule in the stylesheet drops text below 11px.
  const small = [...cssSource.matchAll(/font-size:\s*([\d.]+)px/g)].map((m) => Number(m[1])).filter((px) => px > 0 && px < 11);
  assert.deepEqual(small, []);

  for (const styles of [depStyles, pgStyles]) {
    const title = styles.title || styles.axisTitle;
    assert.equal(Number(title.fontWeight), 600);
    assert.equal(title.fontSize, "var(--sg-text-md)");
  }
  assert.equal(depStyles.hwChoiceBase.fontSize, "var(--sg-text-md)");
  assert.equal(depStyles.selectorRowLabel.fontSize, "var(--sg-text-md)");
  assert.equal(depStyles.selectorRowLabel.lineHeight, "16px");
  assert.equal(depStyles.hwSubtitle.fontSize, "var(--sg-text-xs)");
  assert.equal(pgStyles.chip.fontSize, "var(--sg-text-md)");
  assert.equal(pgStyles.axisTitle.fontSize, "var(--sg-text-md)");
  assert.equal(depStyles.commandPre.fontSize, "var(--sg-text-sm)");
  assert.equal(depStyles.vendorLabel.fontSize, "var(--sg-text-xs)");
  assert.equal(Number(depStyles.vendorLabel.fontWeight), 600);

  const badge = cssBlock(".sg-badge");
  for (const rule of [/min-height:\s*22px;/, /border-radius:\s*10px;/, /font-size:\s*var\(--sg-text-xs\);/, /font-weight:\s*600;/]) assert.match(badge, rule);
  assert.doesNotMatch(badge, /\bborder:/);
  assert.match(cssBlock(".sg-badge::before"), /width:\s*6px;\s*height:\s*6px;/);
  for (const [name, source] of Object.entries(commandCards)) assert.match(source, /className=\x22sg-badge/, name);

  const select = cssBlock(".sg-command-visualizer .sg-command-select,\n.sgd-builder-select-trigger,\n.sgc-dir-mobile-select");
  for (const rule of [/min-height:\s*28px;/, /border-radius:\s*var\(--sg-radius-control\);/, /font-weight:\s*500;/]) assert.match(select, rule);

  const chip = cssBlock(".sgc-model-tag");
  for (const rule of [/border:\s*1px solid var\(--sg-line\);/, /color:\s*var\(--sg-muted\);/, /font-size:\s*var\(--sg-text-xs\);/, /font-weight:\s*500;/]) assert.match(chip, rule);
  assert.doesNotMatch(cssSource, /\.sgc-recipe-tags > span:hover/);
  // Keep original indigo pill styling on recipe tags while preventing dark link border bleed.
  assert.match(cssSource, /\.sgc-recipe-tags > :is\(a, span\)\s*\{[^}]*border-radius:\s*999px;/);
  assert.match(cssSource, /\.sgc-recipe-tags > a\.link\s*\{\s*border-color:\s*transparent;/);
});

test("controls draw 26 and 28px with a mouse and 36px on touch, with 44px targets and one cURL Copy", () => {
  assert.equal(depStyles.iconButton.minHeight, "26px");
  assert.equal(pgStyles.iconButton.minHeight, "26px");
  assert.equal(depStyles.hwChoiceBase.minHeight, "28px");
  assert.equal(pgStyles.chip.minHeight, "28px");

  const at = cssSource.indexOf("/* Touch screens at every width, in both orientations, draw controls at 36px.");
  const touch = cssSource.slice(at, cssSource.indexOf("\n}", at));
  assert.ok(at >= 0);
  assert.match(touch, /\.sg-command-select, \[data-fixed="true"\]\),\s*\.sgd-builder-select-trigger,\s*\.sgc-dir-mobile-select,\s*\.sgc-pill,\s*\.sgc-dir-btn\s*\{[^}]*min-height:\s*36px !important;/);
  // A 1px border and a 5px reach on each side turn 36px into 44px. Rows keep 10px, so targets never overlap.
  assert.match(touch, /::after\s*\{\s*content:\s*"";\s*position:\s*absolute;\s*inset:\s*-5px 0;/);
  assert.match(touch, /:is\(\.sg-hw-choices, \.sg-sel-choices, \.sg-pg-row-controls\)\s*\{\s*row-gap:\s*10px !important;/);
  assert.match(touch, /:is\(\.sg-modal-foot, \.sg-curl-foot-actions\) > \.sg-command-action-btn,[^{]*\{\s*min-height:\s*44px !important;/);
  assert.match(touch, /\.sgc-model-tag\s*\{[^}]*min-height:\s*32px;/);
  assert.match(touch, /\.sgc-model-card-tags\s*\{\s*row-gap:\s*12px;/);
  // A shared :is() list takes the weight of its strongest selector and would override these insets.
  assert.doesNotMatch(touch, /:is\([^)]*\.sgc-model-tag[^)]*\)::after/);
  assert.match(touch, /\n  \.sgc-model-tag::after\s*\{\s*inset:\s*-7px -2px;/);
  assert.doesNotMatch(touch, /\.sgc-recipe-tags/);

  for (const [name, source] of [["Deployment", deploymentSource], ["Playground", playgroundSource]]) {
    const heads = source.match(/sg-curl-head-copy/g) || [];
    const feet = source.match(/sg-curl-foot-copy/g) || [];
    assert.ok(heads.length > 0, name);
    assert.equal(heads.length, feet.length, `${name} pairs each header Copy with a footer Copy`);
    assert.equal((source.match(/className="sg-curl-foot-actions"/g) || []).length, feet.length, name);
  }
  assert.match(cssSource, /\n\.sg-curl-foot-copy\s*\{\s*display:\s*none !important;/);
  assert.match(cssSource, /@media \(max-width: 639\.98px\), \(pointer: coarse\)\s*\{\s*\.sg-curl-foot-copy\s*\{\s*display:\s*inline-flex !important;\s*\}\s*\.sg-curl-head-copy\s*\{\s*display:\s*none !important;/);
  assert.equal((deploymentSource.match(/className="sg-command-action-btn sg-dep-disclosure-btn"/g) || []).length, 3);
});

test("icons render a 1.25px stroke and callouts share one 16px icon slot", () => {
  const icons = [...directorySource.matchAll(/<svg[^>]*?width="([\d.]+)"[^>]*?viewBox="0 0 ([\d.]+) [\d.]+"[^>]*?strokeWidth="([\d.]+)"/g)];
  assert.ok(icons.length >= 12);
  for (const [tag, size, box, stroke] of icons) {
    assert.ok(Math.abs((stroke * size) / box - 1.25) < 0.01, tag);
  }
  for (const source of [deploymentSource, playgroundSource]) assert.match(source, /strokeWidth: Number\(\(\(1\.25 \* box\) \/ dim\)\.toFixed\(3\)\)/);
  assert.match(agentxSource, /width: 14, height: 14, viewBox: "0 0 16 16",[^}]*strokeWidth: 1\.429,/);

  assert.match(cssBlock(".callout"), /gap:\s*12px;/);
  // The first line is 20px tall, so 2px centers a 16px icon on it.
  assert.match(cssBlock('.callout [data-component-part="callout-icon"]'), /width:\s*16px;\s*height:\s*16px;\s*margin-top:\s*2px !important;/);
  assert.match(cssBlock('.callout[data-callout-type="warning"]'), /border-color:\s*var\(--sg-warn-border\);\s*background:\s*var\(--sg-warn-bg\);/);
  for (const { mtpWarn } of [depStyles, pgStyles]) {
    assert.equal(mtpWarn.background, "var(--sg-warn-bg)");
    assert.equal(mtpWarn.color, "var(--sg-warn-ink)");
    assert.equal(mtpWarn.borderRadius, "var(--sg-radius-inner)");
  }
});

test("body text loads every weight, and the Playground shows a diff gutter only for a diff", () => {
  const { fonts } = JSON.parse(readFileSync(new URL("docs.json", root), "utf8"));
  assert.deepEqual(fonts, { heading: { family: "Plus Jakarta Sans", weight: 600 }, body: { family: "Hanken Grotesk" } });
  assert.match(playgroundSource, /const hasDiff = diffLines\.some\(\(d\) => d\.kind !== "unchanged"\);/);
  assert.match(playgroundSource, /\{hasDiff && \(/);
  assert.equal(depStyles.benchTableHead.textAlign, "right");
  assert.equal(depStyles.benchTableValue.textAlign, "right");
  assert.equal(depStyles.benchTableValue.fontVariantNumeric, "tabular-nums");

  // Select sizer cap, keyboard highlight specificity across all select menus, concentric option radius,
  // uniform 4px menu offset, fine-pointer borderless Provider sort trigger, Playground draft-token steppers,
  // HiCache size range/unit/input, Ming Layers unit, and Mamba tabular-nums.
  assert.match(cssSource, /\.sg-dep-stepper input\s*\{[^}]*font-size:\s*var\(--sg-text-md\);/);
  assert.match(cssSource, /\.sg-num-roll\s*\{[^}]*font-size:\s*var\(--sg-text-md\);/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-sizer\s*\{[^}]*max-width:\s*70px;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-command-select-option:not\(:disabled\)\[aria-selected=\x22true\x22\]\[data-highlighted=\x22true\x22\]/);
  assert.match(cssSource, /\.sgd-builder-select-option\[aria-selected=\x22true\x22\]\[data-highlighted=\x22true\x22\]/);
  assert.match(cssSource, /\.sgc-dir-mobile-select-option\[aria-selected=\x22true\x22\]\[data-highlighted=\x22true\x22\]/);
  assert.match(cssSource, /\.sgc-dir-mobile-select-option\s*\{[^}]*border-radius:\s*3px;/);
  assert.match(cssSource, /\.sgc-dir-sort-menu\s*\{[^}]*top:\s*calc\(100% \+ 4px\);/);
  assert.match(cssSource, /@media \(hover: hover\) and \(pointer: fine\)\s*\{\s*\.sgc-provider-order\s*\{[^}]*border-color:\s*transparent;[^}]*background:\s*transparent;/);
  assert.match(playgroundSource, /setOpenSelectAlignEnd\(rect\.right >= estimatedWidth \+ 16\)/);
  assert.match(deploymentSource, /setTopologyAlignEnd\(r\.right >= 220 \+ 16\)/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-num\s*\{[^}]*width:\s*46px;[^}]*text-align:\s*center;/);
  assert.match(cssSource, /\.sg-command-visualizer \.sg-pg-slider-val:has\(\+ \.sg-dep-reset-btn\)\s*\{[^}]*justify-items:\s*center;[^}]*margin-right:\s*5px;/);
  assert.match(playgroundSource, /className=\x22sg-num-roll sg-pg-slider-roll\x22/);
  assert.match(playgroundSource, /className=\x22sg-pg-slider-num\x22/);
  const museSparkSrc = readFileSync(new URL("src/snippets/configs/meta-models/muse-spark.jsx", root), "utf8");
  assert.match(museSparkSrc, /id:\s*\x22draftTokens\x22[^\n]*control:\s*\x22slider\x22/);
  assert.match(museSparkSrc, /id:\s*\x22hicacheSize\x22[\s\S]{0,220}unit:\s*\x22GB \/ rank\x22[\s\S]{0,220}min:\s*8,\s*max:\s*400,\s*step:\s*8,\s*numericInput:\s*true/);
  const mingSrc = readFileSync(new URL("src/snippets/configs/inclusionAI/ming-image.jsx", root), "utf8");
  assert.match(mingSrc, /id:\s*\x22layers\x22[\s\S]{0,120}unit:\s*\x22layers\x22/);
  for (const calcFile of [
    "src/snippets/_qwen38_mamba_ratio_calculator.jsx",
    "src/snippets/_kimi_k31_mamba_ratio_calculator.jsx",
    "src/snippets/_kimi_k3_mamba_ratio_calculator.jsx",
  ]) {
    const calcSrc = readFileSync(new URL(calcFile, root), "utf8");
    assert.match(calcSrc, /fontSize:\s*\x2226px\x22[^}]*fontVariantNumeric:\s*\x22tabular-nums\x22/, calcFile);
  }
});
