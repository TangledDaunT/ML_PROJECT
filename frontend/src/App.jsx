import { useEffect, useMemo, useState } from "react";

const MODEL_NAMES = ["SVM", "Random Forest", "KNN", "Decision Tree"];
const API_URL = import.meta.env.VITE_PREDICTION_API_URL || "http://localhost:8000";
const fmt = (value, digits = 1) =>
  Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
const pct = (value) => `${fmt(Number(value) * 100)}%`;

function SectionHeading({ eyebrow, title, detail }) {
  return (
    <div className="section-heading">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h2>{title}</h2>
      </div>
      {detail && <p className="section-detail">{detail}</p>}
    </div>
  );
}

function EmptyState() {
  return (
    <section className="empty-panel">
      <div className="empty-icon" aria-hidden="true">↗</div>
      <p className="eyebrow">Waiting for your run</p>
      <h2>No training results yet</h2>
      <p>
        This dashboard only displays data exported by the Colab training
        notebook. Run <code>colab/crop_pest_training.ipynb</code>, then place
        its <code>dashboard_data.json</code> in{" "}
        <code>frontend/public/data/</code> and refresh.
      </p>
      <div className="empty-checklist">
        <span><b>01</b> Run the notebook with your image folders</span>
        <span><b>02</b> Copy the generated dashboard JSON</span>
        <span><b>03</b> Refresh to explore measured results</span>
      </div>
      <p className="no-fabrication">No sample scores or placeholder charts are shown.</p>
    </section>
  );
}

function Distribution({ counts }) {
  const entries = Object.entries(counts || {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...entries.map(([, count]) => count));
  return (
    <div className="distribution">
      {entries.map(([category, count], index) => (
        <div className="distribution-row" key={category}>
          <span className="distribution-label">{category}</span>
          <div className="bar-track">
            <div className={`bar-fill tone-${index % 6}`} style={{ width: `${(count / max) * 100}%` }} />
          </div>
          <strong>{count.toLocaleString()}</strong>
        </div>
      ))}
    </div>
  );
}

function ModelComparison({ models }) {
  const rows = MODEL_NAMES.filter((name) => models[name]).map((name) => [name, models[name]]);
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th>Model</th><th>Accuracy</th><th>Macro precision</th><th>Macro recall</th><th>Macro F1</th><th>Training time</th></tr></thead>
        <tbody>
          {rows.map(([name, model]) => (
            <tr key={name}>
              <th>{name}</th>
              <td>{pct(model.accuracy)}</td>
              <td>{pct(model.precision)}</td>
              <td>{pct(model.recall)}</td>
              <td className="metric-strong">{pct(model.macro_f1)}</td>
              <td>{fmt(model.training_time_seconds, 2)} s</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="table-note">All metrics use the held-out test split. Training time includes validation trials and the final train + validation refit.</p>
    </div>
  );
}

function MetricBars({ models }) {
  return (
    <div className="metric-bars">
      {MODEL_NAMES.filter((name) => models[name]).map((name, index) => {
        const model = models[name];
        return (
          <div className="metric-model" key={name}>
            <div className="metric-model-name"><span className={`model-dot dot-${index}`} />{name}</div>
            {["accuracy", "precision", "recall", "macro_f1"].map((key) => (
              <div className="metric-line" key={key}>
                <span>{key === "macro_f1" ? "Macro F1" : key[0].toUpperCase() + key.slice(1)}</span>
                <div className="bar-track"><div className={`bar-fill tone-${index}`} style={{ width: `${Math.min(100, Math.max(0, Number(model[key]) * 100))}%` }} /></div>
                <strong>{pct(model[key])}</strong>
              </div>
            ))}
          </div>
        );
      })}
    </div>
  );
}

function Matrix({ matrix, categories }) {
  const max = Math.max(1, ...(matrix || []).flat());
  if (!matrix?.length) return <p className="muted">Confusion matrix is not available in this export.</p>;
  return (
    <div className="matrix-scroll">
      <table className="matrix">
        <thead><tr><th>Actual ↓ / Predicted →</th>{categories.map((category) => <th key={category}>{category}</th>)}</tr></thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={categories[i]}>
              <th>{categories[i]}</th>
              {row.map((value, j) => {
                const intensity = Math.round((value / max) * 72);
                return <td key={categories[j]} title={`${categories[i]} predicted as ${categories[j]}: ${value}`} style={{ backgroundColor: i === j ? `rgba(93, 121, 72, ${0.08 + intensity / 100})` : `rgba(190, 113, 62, ${intensity / 180})` }}>{value}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Predictor({ available, models }) {
  const [file, setFile] = useState(null);
  const [model, setModel] = useState(MODEL_NAMES.find((name) => models[name]) || "SVM");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    setResult(null);
    const body = new FormData();
    body.append("file", file);
    body.append("model", model);
    try {
      const response = await fetch(`${API_URL}/predict`, { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Prediction request failed.");
      setResult(payload);
    } catch (requestError) {
      setError(requestError.message || "Prediction service could not be reached.");
    } finally {
      setBusy(false);
    }
  }

  if (!available) {
    return <div className="prediction-empty"><span className="status-dot" />Prediction needs the trained model artifacts and the local FastAPI service. Train in Colab, copy the exported <code>models/</code> and <code>label_mapping.json</code> into <code>artifacts/</code>, then start the backend.</div>;
  }
  return (
    <div className="predictor-grid">
      <form className="upload-form" onSubmit={submit}>
        <label className="upload-drop">
          <span className="upload-mark">＋</span>
          <strong>{file ? file.name : "Choose a pest image"}</strong>
          <small>JPG, PNG or WebP</small>
          <input type="file" accept="image/*" onChange={(event) => setFile(event.target.files?.[0] || null)} />
        </label>
        <div className="upload-controls">
          <label>Classifier
            <select value={model} onChange={(event) => setModel(event.target.value)}>{MODEL_NAMES.filter((name) => models[name]).map((name) => <option key={name}>{name}</option>)}</select>
          </label>
          <button className="primary-button" disabled={!file || busy}>{busy ? "Classifying…" : "Classify image"}</button>
        </div>
        {error && <p className="error-message" role="alert">{error}</p>}
      </form>
      {result ? (
        <div className="prediction-result">
          <p className="eyebrow">Model output · {result.model}</p>
          <h3>{result.category}</h3>
          <p>Model confidence <strong>{pct(result.confidence)}</strong></p>
          <p className="table-note">For learning and demonstration only—not pesticide or treatment advice.</p>
        </div>
      ) : <div className="prediction-note">Upload a sample to see the selected model’s output. Confidence is a model score, not a guarantee of correct identification.</div>}
    </div>
  );
}

export default function App() {
  const [data, setData] = useState(null);
  const [loadError, setLoadError] = useState(false);
  const [predictionAvailable, setPredictionAvailable] = useState(false);
  const [selectedModel, setSelectedModel] = useState("SVM");

  useEffect(() => {
    fetch("/data/dashboard_data.json")
      .then((response) => {
        if (!response.ok) throw new Error("Dashboard data not found");
        return response.json();
      })
      .then((payload) => {
        if (!payload || payload.schema_version !== 1 || !payload.dataset || !payload.models) throw new Error("Unsupported dashboard data");
        setData(payload);
      })
      .catch(() => setLoadError(true));
  }, []);

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((response) => response.ok ? response.json() : null)
      .then((health) => setPredictionAvailable(Boolean(health?.prediction_available)))
      .catch(() => setPredictionAvailable(false));
  }, []);

  const categories = useMemo(() => Object.keys(data?.dataset?.category_counts || {}), [data]);
  const currentModel = data?.models?.[selectedModel] || data?.models?.[MODEL_NAMES.find((name) => data?.models?.[name])];
  const summary = data?.dataset;

  return (
    <>
      <header className="topbar">
        <a className="brand" href="#" aria-label="Fieldnotes home"><span className="brand-mark">f.</span><span>fieldnotes<small>IMAGE CLASSIFICATION LAB</small></span></a>
        <nav aria-label="Main navigation"><a href="#dataset">Dataset</a><a href="#methods">Methods</a><a href="#results">Results</a><a href="#uses">Uses</a></nav>
        <span className="topbar-tag"><span className="status-dot" />{data ? "Results loaded" : "Awaiting run"}</span>
      </header>
      <main>
        <section className="hero">
          <div className="hero-copy">
            <p className="eyebrow">A small study in visual patterns</p>
            <h1>Crop pests,<br /><em>seen differently.</em></h1>
            <p className="hero-description">Explore an image collection and compare four classic classifiers using handcrafted color, texture, and shape descriptors.</p>
            <a className="text-link" href={data ? "#dataset" : "#results"}>{data ? "Explore this run" : "How to add results"} <span>↘</span></a>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="hero-stamp">FIELD<br />STUDY<br /><b>№ 01</b></div>
            <div className="orbit orbit-one" /><div className="orbit orbit-two" />
            <div className="hero-sun" /><div className="hero-leaf leaf-a" /><div className="hero-leaf leaf-b" />
            <span className="art-caption">OBSERVE · COMPARE · LEARN</span>
          </div>
        </section>

        {!data && <div id="results" className="content-width"><EmptyState />{loadError && <p className="load-note">No dashboard data file was found at <code>frontend/public/data/dashboard_data.json</code>.</p>}</div>}

        {data && <>
          <section className="content-width" id="dataset">
            <SectionHeading eyebrow="01 / Collection" title="The dataset at a glance" detail="Counts and image dimensions are read from the generated training export." />
            <div className="stats-grid">
              <article className="stat-card"><span>Images analyzed</span><strong>{summary.image_count.toLocaleString()}</strong><small>usable image files</small></article>
              <article className="stat-card"><span>Categories</span><strong>{summary.category_count}</strong><small>folder-derived labels</small></article>
              <article className="stat-card"><span>Unique dimensions</span><strong>{summary.dimensions.unique_count}</strong><small>source image sizes</small></article>
              <article className="stat-card"><span>Descriptors</span><strong>{data.preparation.feature_count}</strong><small>handcrafted features</small></article>
            </div>
            <div className="two-column dataset-panels">
              <article className="panel"><div className="panel-heading"><h3>Category distribution</h3><span>{summary.category_count} labels</span></div><Distribution counts={summary.category_counts} /></article>
              <article className="panel"><div className="panel-heading"><h3>Image dimensions</h3><span>Most common sizes</span></div><div className="dimension-list">{summary.dimensions.most_common.map((item) => <div key={item.size}><span>{item.size} px</span><strong>{item.count.toLocaleString()} images</strong></div>)}</div></article>
            </div>
            <div className="split-ribbon"><div><p className="eyebrow">Reproducible stratified split</p><p>{summary.splits.strategy}</p></div><div className="split-counts">{["train", "validation", "test"].map((key) => <span key={key}><b>{summary.splits[key].toLocaleString()}</b>{key}</span>)}</div><span className="seed">seed {summary.splits.seed}</span></div>
            <div className="gallery-heading"><h3>Field samples</h3><span>One image sample from every category</span></div>
            <div className="sample-grid">{data.samples?.map((sample) => <figure key={sample.category}><img src={sample.image} alt={`${sample.category} sample`} loading="lazy" /><figcaption><span>{sample.category}</span><small>{sample.source}</small></figcaption></figure>)}</div>
          </section>

          <section className="content-width method-section" id="methods">
            <SectionHeading eyebrow="02 / Feature craft" title="From pixels to descriptors" detail={`${data.preparation.feature_count} numeric descriptors, extracted from a uniform resize. Shape cues are approximations, not annotated pest masks.`} />
            <div className="feature-cards">
              {Object.entries(data.preparation.feature_groups).map(([group, count], index) => <article className="feature-card" key={group}><span className={`feature-number fnum-${index}`}>0{index + 1}</span><p className="eyebrow">{count} features</p><h3>{group}</h3><p>{data.preparation[group.toLowerCase()]}</p></article>)}
            </div>
            <div className="preparation-note"><strong>Preparation & evaluation</strong><span>Resize: {data.preparation.resize}. {data.preparation.scaling} {data.preparation.model_selection}</span></div>
          </section>

          <section className="results-section" id="results">
            <div className="content-width">
              <SectionHeading eyebrow="03 / Model notebook" title="Four ways to read an image" detail="Test-set results only. Parameters were selected on the validation split; no test scores were used for selection." />
              <div className="results-panel"><ModelComparison models={data.models} /><MetricBars models={data.models} /></div>
              <div className="detail-toolbar"><div><p className="eyebrow">Model detail</p><h3>Where does it get confused?</h3></div><label>Choose a model<select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>{MODEL_NAMES.filter((name) => data.models[name]).map((name) => <option key={name}>{name}</option>)}</select></label></div>
              {currentModel && <div className="two-column detail-grid">
                <article className="panel matrix-panel"><div className="panel-heading"><h3>Confusion matrix</h3><span>Rows: actual · columns: predicted</span></div><Matrix matrix={currentModel.confusion_matrix} categories={categories} /></article>
                <article className="panel per-category-panel"><div className="panel-heading"><h3>Per-category scores</h3><span>Test split</span></div><div className="table-wrap"><table><thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>{categories.map((category) => { const item = currentModel.per_category?.[category]; return <tr key={category}><th>{category}</th><td>{pct(item?.precision)}</td><td>{pct(item?.recall)}</td><td>{pct(item?.f1)}</td><td>{item?.support ?? "—"}</td></tr>; })}</tbody></table></div></article>
              </div>}
              <div className="importance-panel panel"><div className="panel-heading"><div><p className="eyebrow">Interpretability</p><h3>Feature importance</h3></div><span>Available for tree-based models only</span></div><div className="importance-grid">{MODEL_NAMES.filter((name) => data.models[name]).map((name) => { const items = data.models[name].feature_importance; return <div key={name} className="importance-model"><h4>{name}</h4>{items?.length ? items.slice(0, 10).map((item) => <div className="importance-row" key={item.feature}><span>{item.feature}</span><div className="bar-track"><div className="bar-fill tone-1" style={{ width: `${Math.max(1, item.importance / items[0].importance * 100)}%` }} /></div><b>{fmt(item.importance, 3)}</b></div>) : <p className="muted">This model does not provide native feature importance.</p>}</div>; })}</div></div>
            </div>
          </section>

        </>}
        <section className="content-width prediction-section">
          <SectionHeading eyebrow="04 / Optional exploration" title="Try an image" detail="Predictions are for educational exploration only and are not agricultural treatment guidance." />
          <Predictor available={predictionAvailable && Boolean(data)} models={data?.models || {}} />
        </section>
        <section className="content-width uses-section" id="uses">
          <SectionHeading eyebrow="05 / Uses" title="A learning tool, not a field prescription" />
          <div className="uses-grid">
            <article><span>01</span><h3>Learn categories</h3><p>Browse examples and become familiar with the labels included in this image collection.</p></article>
            <article><span>02</span><h3>Explore balance</h3><p>See how many examples each category contributes and how the evaluation split was constructed.</p></article>
            <article><span>03</span><h3>Compare methods</h3><p>Study how four classical machine learning approaches perform on the same held-out data.</p></article>
            <article><span>04</span><h3>Demonstrate vision</h3><p>Use handcrafted image descriptors to illustrate how image-based classification works.</p></article>
          </div>
          <p className="disclaimer">A model output is not a verified diagnosis and must not be used to select pesticides or treatments.</p>
        </section>
      </main>
      <footer><span>fieldnotes <i>·</i> Crop pest image classification</span><span>{data ? `Generated ${new Date(data.generated_at).toLocaleString()}` : "A reproducible classical ML study"}</span></footer>
    </>
  );
}
