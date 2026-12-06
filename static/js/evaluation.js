/*
 * Evaluation dashboard controller: fetch /api/evaluation and render the
 * metrics, confusion matrix, tables and saved plots.
 */
(function () {
  "use strict";
  const el = (id) => document.getElementById(id);
  const btn = el("runEvalBtn");

  function fmt(value) {
    return value === null || value === undefined ? "—" : value;
  }
  function pct(value) {
    return value === null || value === undefined ? "—" : Math.round(value * 100) + "%";
  }

  btn.addEventListener("click", run);

  async function run() {
    el("evalError").classList.add("d-none");
    el("evalResults").classList.add("d-none");
    el("evalLoading").classList.remove("d-none");
    el("evalIntro").classList.add("d-none");
    btn.disabled = true;

    try {
      const res = await fetch("/api/evaluation");
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || "Evaluation failed.");
      render(data);
      el("evalResults").classList.remove("d-none");
    } catch (err) {
      const box = el("evalError");
      box.className = "alert alert-danger";
      box.innerHTML = "<i class='bi bi-x-octagon me-1'></i>" + (err.message || "Unexpected error.");
      box.classList.remove("d-none");
    } finally {
      el("evalLoading").classList.add("d-none");
      btn.disabled = false;
    }
  }

  function render(data) {
    const m = data.metrics;
    el("evalAcc").textContent = pct(m.classification_accuracy);
    el("evalPrec").textContent = pct(m.detection_precision);
    el("evalRec").textContent = pct(m.detection_recall);
    el("evalTime").innerHTML = fmt(m.mean_time_ms) + "<small>ms</small>";

    // Per-class table.
    const cbody = document.querySelector("#evalClassTable tbody");
    cbody.innerHTML = Object.entries(m.per_class).map(function (entry) {
      const label = entry[0], v = entry[1];
      if (v.support === 0 && v.precision === null) return "";
      return "<tr><td>" + label + "</td><td>" + fmt(v.precision) + "</td><td>" +
        fmt(v.recall) + "</td><td>" + fmt(v.f1) + "</td><td>" + v.support + "</td></tr>";
    }).join("") || "<tr><td colspan='5' class='text-muted'>No data</td></tr>";

    // Method comparison.
    const mbody = document.querySelector("#evalMethodTable tbody");
    mbody.innerHTML = data.comparison.map(function (c) {
      return "<tr><td>" + c.method + "</td><td>" + pct(c.accuracy) + "</td><td>" +
        pct(c.detection_recall) + "</td></tr>";
    }).join("");

    // Confusion matrix.
    renderConfusion(m);

    // Plots.
    const plots = data.plots || {};
    [["plotConfusion", "confusion_matrix"], ["plotPerClass", "per_class_metrics"],
     ["plotMethod", "method_comparison"]].forEach(function (pair) {
      const img = el(pair[0]);
      if (plots[pair[1]]) { img.src = plots[pair[1]]; img.classList.remove("d-none"); }
      else img.classList.add("d-none");
    });

    // Per-image table.
    const ibody = document.querySelector("#evalImageTable tbody");
    ibody.innerHTML = m.per_image.map(function (r) {
      const gt = r.gt.join(", ") || "—";
      const pr = r.predicted.join(", ") || "—";
      const cls = r.correct === r.gt.length ? "text-success" : "text-danger";
      return "<tr><td class='small'>" + r.image + "</td><td class='small'>" + gt +
        "</td><td class='small'>" + pr + "</td><td class='" + cls + "'>" +
        r.correct + " / " + r.gt.length + "</td><td>" + r.time_ms + "</td></tr>";
    }).join("");
  }

  function renderConfusion(m) {
    const labels = m.confusion_labels;
    const matrix = m.confusion_matrix;
    const table = el("confusionTable");
    let html = "<thead><tr><th>GT \\ Pred</th>";
    labels.forEach(function (l) { html += "<th class='small gsr-rot'>" + l + "</th>"; });
    html += "</tr></thead><tbody>";
    labels.forEach(function (a) {
      html += "<tr><th class='small text-start'>" + a + "</th>";
      labels.forEach(function (b) {
        const v = matrix[a][b];
        const bg = v > 0 ? (a === b ? "table-success" : "table-danger") : "";
        html += "<td class='" + bg + "'>" + (v || "") + "</td>";
      });
      html += "</tr>";
    });
    html += "</tbody>";
    table.innerHTML = html;
  }
})();
