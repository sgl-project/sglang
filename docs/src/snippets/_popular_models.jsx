// Auto-rotating carousel over the shared list in
// /src/snippets/configs/popular-models.jsx:
//
//   <PopularModels models={popularModels} variant="hero" />   // docs home
//   <PopularModels models={popularModels} />                  // cookbook home
//
//   variant="hero"   full-width banner per model — headline, blurb, tags, CTA,
//                    brand tile, from the entry's `hero` block.
//   variant="strip"  (default) one compact line per model — brand mark, name,
//                    tags, "Open" button. No prose; the tags carry the pitch.
//
// Below 1024px both variants draw the same compact preview bar. custom.css picks
// the layout with media queries, so the server markup matches the hydrated page.
//
// Rotation pauses on hover/focus and after a swipe, and is skipped under
// prefers-reduced-motion.
//
// One export for both shapes: Mintlify evaluates each exported component on its
// own at hydration, so anything two components would share (rotation state, the
// timer, the control cluster) has to sit inside one — module-level helpers are
// out of scope by the time this runs.

export const PopularModels = ({
  models = [],
  variant = "strip",
  // A hero blurb takes longer to read than one line of tags.
  interval = variant === "hero" ? 9000 : 6000,
  label = "Popular models",
}) => {
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);
  const [reduceMotion, setReduceMotion] = useState(false);
  const [instantTrack, setInstantTrack] = useState(false);
  const trackRef = useRef(null);
  const swipeRef = useRef(null);
  const prevActiveRef = useRef(0);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => setReduceMotion(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  const count = models.length;
  const isHero = variant === "hero";

  // Functional update so the timer never closes over a stale index.
  const goTo = (nextFn, pauseAfter = false) => {
    if (pauseAfter) setPaused(true);
    setIndex((cur) => {
      const next = typeof nextFn === "function" ? nextFn(cur) : nextFn;
      const clamped = count ? Math.max(0, Math.min(count - 1, next)) : 0;
      setInstantTrack(Math.abs(clamped - cur) > 1);
      return clamped;
    });
  };

  useEffect(() => {
    if (count < 2 || paused || reduceMotion) return;
    const id = window.setInterval(
      () => goTo((i) => (i + 1) % count, false),
      Math.max(2000, interval)
    );
    return () => window.clearInterval(id);
  }, [count, paused, reduceMotion, interval]);

  // A shortened list must not leave the track parked past its last slide.
  const active = count ? Math.min(index, count - 1) : 0;
  useEffect(() => {
    prevActiveRef.current = active;
  }, [active]);

  if (!count) return null;

  // Horizontal swipe. `touch-action: pan-y` leaves vertical scrolling to the
  // browser, and the axis locks on the first 8px so a page scroll never moves
  // the track. The offset goes straight to the track to keep a drag off React.
  const setDrag = (px) => {
    const track = trackRef.current;
    if (!track) return;
    if (px === null) {
      track.style.removeProperty("--sg-pop-drag");
      delete track.dataset.dragging;
      return;
    }
    track.style.setProperty("--sg-pop-drag", `${px}px`);
    track.dataset.dragging = "true";
  };

  const onTouchStart = (e) => {
    setPaused(true);
    swipeRef.current =
      count > 1 && e.touches.length === 1
        ? { x: e.touches[0].clientX, y: e.touches[0].clientY, dx: 0, axis: null }
        : null;
  };

  const onTouchMove = (e) => {
    const swipe = swipeRef.current;
    if (!swipe) return;
    const dx = e.touches[0].clientX - swipe.x;
    const dy = e.touches[0].clientY - swipe.y;
    if (!swipe.axis && Math.max(Math.abs(dx), Math.abs(dy)) > 8) {
      swipe.axis = Math.abs(dx) > Math.abs(dy) ? "x" : "y";
      if (swipe.axis === "x") setPaused(true);
    }
    if (swipe.axis !== "x") return;
    swipe.dx = dx;
    const pastEnd = (active === 0 && dx > 0) || (active === count - 1 && dx < 0);
    setDrag(pastEnd ? dx * 0.3 : dx);
  };

  const onTouchEnd = () => {
    const swipe = swipeRef.current;
    if (!swipe || swipe.axis !== "x") return;
    setDrag(null);
    if (Math.abs(swipe.dx) < 40) return;
    goTo(Math.max(0, Math.min(count - 1, active + (swipe.dx < 0 ? 1 : -1))), true);
  };

  const onTouchCancel = () => {
    swipeRef.current = null;
    setDrag(null);
  };

  // A drag that ends over the slide link must not also open it.
  const onClickCapture = (e) => {
    if (swipeRef.current && swipeRef.current.axis === "x") e.preventDefault();
    swipeRef.current = null;
  };

  const navButtonStyle = {
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    padding: 0,
    border: "1px solid rgba(255, 255, 255, 0.28)",
    borderRadius: "999px",
    background: "rgba(255, 255, 255, 0.1)",
    color: "rgba(255, 255, 255, 0.92)",
    fontSize: "0.8rem",
    lineHeight: 1,
    cursor: "pointer",
    flexShrink: 0,
  };

  const controls =
    count > 1 ? (
      <span className="sg-pop-controls">
        <button
          type="button"
          onClick={() => goTo((i) => (i - 1 + count) % count, true)}
          aria-label="Previous model"
          style={navButtonStyle}
        >
          <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" style={{ display: "block" }} aria-hidden="true">
            <path d="M9.75 4.25 6 8l3.75 3.75" />
          </svg>
        </button>
        <span className="sg-pop-dots">
          {models.map((m, i) => (
            <button
              key={m.href || m.name}
              type="button"
              onClick={() => goTo(i, true)}
              aria-label={`Show ${m.name}`}
              aria-current={i === active ? "true" : undefined}
              style={{
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                minWidth: "24px",
                minHeight: "24px",
                padding: "0 3px",
                border: 0,
                borderRadius: "999px",
                background: "transparent",
                cursor: "pointer",
              }}
            >
              <span
                aria-hidden="true"
                style={{
                  display: "block",
                  width: i === active ? "clamp(14px, 1.1rem, 18px)" : "clamp(5px, 0.4rem, 7px)",
                  height: "clamp(5px, 0.4rem, 7px)",
                  borderRadius: "999px",
                  background:
                    i === active ? "rgba(255, 255, 255, 0.92)" : "rgba(255, 255, 255, 0.55)",
                  transition: reduceMotion
                    ? "none"
                    : "background 0.25s ease",
                }}
              />
            </button>
          ))}
        </span>
        <button
          type="button"
          onClick={() => goTo((i) => (i + 1) % count, true)}
          aria-label="Next model"
          style={navButtonStyle}
        >
          <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" style={{ display: "block" }} aria-hidden="true">
            <path d="M6.25 4.25 10 8l-3.75 3.75" />
          </svg>
        </button>
      </span>
    ) : null;

  // Only the active slide is opaque: mid-slide, a visible neighbour reads as two
  // half-drawn cards rather than as motion.
  const slideStyle = (i) => ({
    flex: "0 0 100%",
    minWidth: 0,
    opacity: i === active ? 1 : 0,
    pointerEvents: i === active ? "auto" : "none",
    transition: reduceMotion || instantTrack ? "none" : "opacity 0.3s ease",
  });

  const tagChip = (t) => (
    <span
      key={t}
      style={{
        display: "inline-flex",
        alignItems: "center",
        padding: "0.35rem 0.65rem",
        borderRadius: "999px",
        background: "rgba(255, 255, 255, 0.1)",
        color: "rgba(255, 255, 255, 0.9)",
        fontSize: "0.78rem",
        fontWeight: 650,
        lineHeight: 1.2,
        whiteSpace: "normal",
        maxWidth: "100%",
      }}
    >
      <span style={{ textBoxTrim: "trim-both", textBoxEdge: "cap alphabetic" }}>{t}</span>
    </span>
  );

  const heroSlide = (m, i) => {
    const hero = m.hero || {};
    const cta = hero.cta || `Open the ${m.name} cookbook`;
    return (
      <div key={m.href || m.name} aria-hidden={i === active ? undefined : "true"} style={slideStyle(i)}>
        {compactSlide(m, i)}
        <div
          className="sg-pop-banner"
          style={{
            flexWrap: "wrap",
            alignItems: "center",
            gap: "clamp(1.25rem, 3vw, 2rem)",
          }}
        >
          <div style={{ flex: "1 1 24rem", minWidth: 0 }}>
            <a
              href={m.href}
              tabIndex={i === active ? undefined : -1}
              style={{
                display: "block",
                margin: 0,
                color: "#ffffff",
                fontSize: "clamp(1.75rem, 4vw, 2.65rem)",
                fontWeight: 750,
                lineHeight: 1.08,
                letterSpacing: "-0.035em",
                textDecoration: "none",
              }}
            >
              {hero.headline || m.name}
            </a>
            {hero.blurb ? (
              // A div, not a p: MDX rewrites `p` to its own inline element, so a
              // paragraph here would depend on how that element is styled.
              <div
                style={{
                  maxWidth: "48rem",
                  margin: "1rem 0 0",
                  color: "rgba(255, 255, 255, 0.82)",
                  fontSize: "1rem",
                  lineHeight: 1.65,
                }}
              >
                {hero.blurb}
              </div>
            ) : null}
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: "0.5rem",
                marginTop: "1.15rem",
              }}
            >
              {(hero.tags || m.tags || []).map((t) => tagChip(t))}
            </div>
            <a
              href={m.href}
              tabIndex={i === active ? undefined : -1}
              style={{
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                marginTop: "1.35rem",
                padding: "0.72rem 1rem",
                borderRadius: "0.55rem",
                background: "#ffffff",
                color: "#7c2d12",
                fontSize: "0.88rem",
                fontWeight: 750,
                lineHeight: 1.2,
                textAlign: "center",
                textDecoration: "none",
              }}
            >
              {cta}&nbsp;→
            </a>
          </div>
          <a
            href={m.href}
            aria-label={cta}
            tabIndex={i === active ? undefined : -1}
            style={{
              flex: "0 1 12rem",
              minWidth: "10rem",
              marginInline: "auto",
              padding: "0.8rem",
              border: "1px solid rgba(255, 255, 255, 0.22)",
              borderRadius: "0.9rem",
              background: "rgba(255, 255, 255, 0.96)",
              boxShadow: "0 16px 35px rgba(0, 0, 0, 0.22)",
              textDecoration: "none",
            }}
          >
            <div
              role="img"
              aria-label={m.vendor || m.name}
              style={{
                width: "100%",
                aspectRatio: "16 / 9",
                borderRadius: "0.45rem",
                backgroundColor: "#ffffff",
                backgroundImage: `url('${m.logo}')`,
                backgroundPosition: "center",
                backgroundRepeat: "no-repeat",
                backgroundSize: "cover",
              }}
            />
            {hero.caption ? (
              <div
                style={{
                  padding: "0.65rem 0.35rem 0.2rem",
                  color: "#111827",
                  textAlign: "center",
                  fontSize: "0.78rem",
                  fontWeight: 750,
                  letterSpacing: "0.06em",
                  textTransform: "uppercase",
                }}
              >
                {hero.caption}
              </div>
            ) : null}
          </a>
        </div>
      </div>
    );
  };

  // One flat link per model. The grid places the tags under the name on desktop
  // and across the full card width on phones. The hero variant adds a short
  // summary and one row of model facts below 1280px.
  const compactSlide = (m, i) => {
    const hero = m.hero || {};
    const summaryText = hero.summary || hero.blurb || "";
    const chipList = isHero && hero.facts && hero.facts.length ? hero.facts : m.tags || [];
    return (
      <a
        key={m.href || m.name}
        className="sg-pop-compact"
        href={m.href}
        draggable={false}
        aria-hidden={i === active ? undefined : "true"}
        tabIndex={i === active ? undefined : -1}
        style={isHero ? undefined : slideStyle(i)}
      >
        <span
          className="sg-pop-mark"
          role="img"
          aria-label={m.vendor || m.name}
          style={{ backgroundImage: `url('${m.logo}')` }}
        />
        <span className="sg-pop-name">
          <span className="sg-pop-title">{m.name}</span>
          {m.badge ? (
            <span className="sg-pop-badge">
              <span>{m.badge}</span>
            </span>
          ) : null}
        </span>
        {isHero && summaryText ? (
          <span className="sg-pop-summary">{summaryText}</span>
        ) : null}
        <span className="sg-pop-tags">
          {chipList.map((t) => (
            <span key={t} className={isHero ? "sg-pop-tag sg-pop-fact" : "sg-pop-tag"}>
              <span>{t}</span>
            </span>
          ))}
        </span>
        <span className="sg-pop-open">
          <span className="sg-pop-open-label">
            Open{isHero ? <span className="sg-pop-open-extra">&nbsp;cookbook</span> : null}&nbsp;
          </span>
          →
        </span>
      </a>
    );
  };

  return (
    <div className="not-prose">
      <div
        onMouseEnter={() => setPaused(true)}
        onMouseLeave={(e) => setPaused(Boolean(e.currentTarget.querySelector(":focus-visible")))}
        onFocus={() => setPaused(true)}
        onBlur={(e) => setPaused(e.currentTarget.contains(e.relatedTarget) || e.currentTarget.matches(":hover"))}
        role="region"
        className="sg-popular-models"
        data-variant={isHero ? "hero" : "strip"}
        aria-roledescription="carousel"
        aria-label={label}
        style={{
          position: "relative",
          overflow: "hidden",
          margin: isHero ? "0 0 1.5rem" : "1.5rem 0",
          border: "1px solid rgba(251, 146, 60, 0.35)",
          borderRadius: isHero ? "1rem" : "0.9rem",
          background: "linear-gradient(135deg, #111827 0%, #31202f 58%, #9a3412 100%)",
          boxShadow: isHero
            ? "0 20px 45px rgba(17, 24, 39, 0.18)"
            : "0 14px 32px rgba(17, 24, 39, 0.16)",
          color: "#ffffff",
        }}
      >
        <div aria-hidden="true" className="sg-pop-glow" />

        {/* Label left and controls right on desktop. The hero label is the active
            entry's eyebrow, so it lives here and never collides with the controls.
            Below 1024px the controls take their own symmetric row. */}
        <span className="sg-pop-label">
          <span aria-hidden="true">✦</span>
          {isHero ? (
            <span className="sg-pop-label-wide">{((models[active] || {}).hero || {}).eyebrow || label}</span>
          ) : (
            label
          )}
        </span>
        {controls}

        <div
          className="sg-pop-viewport"
          onTouchStart={onTouchStart}
          onTouchMove={onTouchMove}
          onTouchEnd={onTouchEnd}
          onTouchCancel={onTouchCancel}
          onClickCapture={onClickCapture}
        >
          <div
            ref={trackRef}
            className="sg-pop-track"
            style={{
              transform: `translateX(calc(${active} * (-100% - 24px) + var(--sg-pop-drag, 0px)))`,
              transition: reduceMotion || instantTrack ? "none" : "transform 0.3s cubic-bezier(0.32, 0.72, 0, 1)",
            }}
          >
            {models.map((m, i) => (isHero ? heroSlide(m, i) : compactSlide(m, i)))}
          </div>
        </div>
      </div>
    </div>
  );
};
