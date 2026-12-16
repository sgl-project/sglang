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
// end with all of the model's modalities, in vocabulary order. A list filtered by
// modality alone emphasizes that tag; a use-case list emphasizes none.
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
  const current = useCase ? null : modality;

  return (
    <div
      className={`not-prose sgc-model-grid${compact ? " sgc-model-grid--compact" : ""}`}
      role="list"
    >
      {matches.map((m) => {
        return (
          <div key={m.href} className="sgc-model-item" role="listitem">
            <a className="sgc-model-card" href={m.href}>
              <span className="sgc-model-card-vendor">{m.vendor}</span>
              <span className="sgc-model-card-title">{m.title}</span>
              {m.description && !compact ? (
                <span className="sgc-model-card-description" title={m.description}>
                  {m.description}
                </span>
              ) : null}
              <span className="sgc-model-card-tags">
                {m.modalities.map((tag) => (
                  <span
                    key={tag}
                    className="sgc-model-tag"
                    data-current={tag === current ? "true" : undefined}
                  >
                    {labels[tag] || tag}
                  </span>
                ))}
              </span>
            </a>
          </div>
        );
      })}
    </div>
  );
};
