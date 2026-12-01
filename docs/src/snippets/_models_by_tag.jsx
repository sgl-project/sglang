// Model cards for the Cookbook browse pages, picked by the tags in each model page's
// frontmatter, as collected in /src/snippets/cookbook/model-index.jsx:
//
//   <ModelsByTag index={cookbookModelIndex} modality="image" />
//   <ModelsByTag index={cookbookModelIndex} useCase="robotics" modality="action" />
//   <ModelsByTag index={cookbookModelIndex} modality="text" compact />
//
// Both filters are optional and combine with AND. `compact` drops the description
// and packs more cards per row, for long lists. The index is a prop, not an import,
// because Mintlify snippets cannot import each other. Cards keep the sidebar order and
// name the model's other modalities; the filtered one is implied by the section.
// gen_cookbook_model_index.mjs fails on a filter that names an unknown tag or matches
// no page.

export const ModelsByTag = ({ index, modality, useCase, compact = false }) => {
  const models = (index && index.models) || [];
  const labels = (index && index.vocabulary && index.vocabulary.modalities) || {};
  const matches = models.filter(
    (m) =>
      (!modality || m.modalities.includes(modality)) &&
      (!useCase || m.use_cases.includes(useCase))
  );
  if (!matches.length) return null;

  return (
    <div
      className={`not-prose sgc-model-grid${compact ? " sgc-model-grid--compact" : ""}`}
      role="list"
    >
      {matches.map((m) => {
        const others = m.modalities.filter((tag) => tag !== modality);
        return (
          <a key={m.href} className="sgc-model-card" href={m.href} role="listitem">
            <span className="sgc-model-card-vendor">{m.vendor}</span>
            <span className="sgc-model-card-title">{m.title}</span>
            {m.description && !compact ? (
              <span className="sgc-model-card-description" title={m.description}>
                {m.description}
              </span>
            ) : null}
            {others.length ? (
              <span className="sgc-model-card-tags">
                {others.map((tag) => (
                  <span key={tag} className="sgd-chip">
                    {labels[tag] || tag}
                  </span>
                ))}
              </span>
            ) : null}
          </a>
        );
      })}
    </div>
  );
};
