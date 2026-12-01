/*
 * Web del estimador de precio. JavaScript sin dependencias (salvo Leaflet para los mapas).
 *
 * Todo lo que se ve sale de la API real del mismo servidor (fetch a /predict, /explain,
 * /market, /outliers, /health, /metrics y /logs): esta página no lleva datos dentro.
 * El panel "Ver la última llamada a la API" enseña la petición y la respuesta.
 */
"use strict";

const MADRID = [40.4168, -3.7038];
const OPS_REFRESH_MS = 10000;
const HEALTH_REFRESH_MS = 30000;
const ROOM_TYPES = {
  "Entire home/apt": "Vivienda entera",
  "Private room": "Habitación privada",
  "Shared room": "Habitación compartida",
  "Hotel room": "Habitación de hotel",
};
const CHECK_NAMES = {
  modelo: "Modelo",
  catalogo: "Catálogo de barrios",
  ultima_ejecucion: "Última ejecución",
  proveedor_ia: "Proveedor de IA",
};
const STAGE_NAMES = {
  ingesta_s: "Ingesta",
  prediccion_s: "Predicción",
  ia_s: "IA (LLM)",
  escritura_s: "Informes",
};
// Tramos de desviación (€) y su color: azul por debajo de lo estimado, rojo por encima
const DEVIATION_BINS = [
  { max: -60, color: "--div-neg-2", label: "≤ −60 €" },
  { max: -15, color: "--div-neg-1", label: "−60 a −15 €" },
  { max: 15, color: "--div-mid", label: "±15 €" },
  { max: 60, color: "--div-pos-1", label: "15 a 60 €" },
  { max: Infinity, color: "--div-pos-2", label: "≥ 60 €" },
];

const state = {
  catalog: null,
  health: null,
  location: { lat: MADRID[0], lon: MADRID[1] },
  lastListing: null,
  maps: {},
  outliers: [],
  marketLoaded: false,
  opsTimer: null,
};

/* ---------- utilidades ---------- */

const $ = (selector) => document.querySelector(selector);

function esc(value) {
  // Escapa texto antes de meterlo en HTML (las explicaciones del LLM son texto libre)
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

const eur0 = new Intl.NumberFormat("es-ES", { style: "currency", currency: "EUR", maximumFractionDigits: 0 });
const eur2 = new Intl.NumberFormat("es-ES", { style: "currency", currency: "EUR", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const num = (value, digits = 0) =>
  value == null ? "—" : Number(value).toLocaleString("es-ES", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const money = (value, precise = false) => (value == null ? "—" : (precise ? eur2 : eur0).format(value));
const signedMoney = (value) => (value == null ? "—" : (value > 0 ? "+" : value < 0 ? "−" : "") + eur2.format(Math.abs(value)));
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const roomName = (value) => ROOM_TYPES[value] || value || "—";

function dateTime(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString("es-ES", { dateStyle: "medium", timeStyle: "short" });
}

function duration(ms) {
  if (ms == null) return "—";
  return ms < 1000 ? `${num(ms)} ms` : `${num(ms / 1000, 1)} s`;
}

function sentimentText(score) {
  if (score == null) return "sin reseñas";
  const label = score >= 0.6 ? "positivo" : score <= 0.4 ? "negativo" : "neutral";
  return `${num(score, 2)} (${label})`;
}

function deviationColor(deviation) {
  const bin = DEVIATION_BINS.find((b) => deviation <= b.max);
  return cssVar(bin.color);
}

function showError(element, message) {
  element.textContent = message;
  element.hidden = !message;
}

/* ---------- llamadas a la API ---------- */

async function api(method, path, body) {
  // Llama a la API, mide la latencia y guarda la llamada para el panel de evidencia
  const started = performance.now();
  const options = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  let data = null;
  try {
    response = await fetch(path, options);
    data = await response.json().catch(() => null);
  } catch (error) {
    return { ok: false, status: 0, data: { error: "No hay conexión con la API" }, ms: 0 };
  }
  const result = {
    ok: response.ok,
    status: response.status,
    data,
    requestId: response.headers.get("X-Request-ID"),
    ms: Math.round(performance.now() - started),
  };
  if (method !== "GET" || path.startsWith("/market") || path.startsWith("/outliers")) {
    renderLastCall(method, path, body, result);
  }
  return result;
}

function apiErrorText(result) {
  const data = result.data || {};
  let text = data.error || `Error ${result.status}`;
  if (Array.isArray(data.detalle) && data.detalle.length) {
    text += ": " + data.detalle.map((d) => `${d.campo} (${d.error})`).join("; ");
  }
  if (data.request_id) text += ` · request_id ${data.request_id}`;
  return text;
}

function renderLastCall(method, path, body, result) {
  const shown = JSON.stringify(result.data, null, 2);
  const trimmed = shown && shown.length > 3000 ? shown.slice(0, 3000) + "\n… (recortado)" : shown;
  const box = $("#last-call");
  box.innerHTML = `
    <summary>Ver la última llamada a la API · ${esc(method)} ${esc(path.split("?")[0])} → ${result.status} en ${duration(result.ms)}</summary>
    <p class="meta-line">request_id: <code>${esc(result.requestId || "—")}</code> (también en el log del servidor)</p>
    ${body !== undefined ? `<h3>Petición</h3><pre>${esc(JSON.stringify(body, null, 2))}</pre>` : ""}
    <h3>Respuesta</h3><pre>${esc(trimmed)}</pre>`;
}

/* ---------- pestañas ---------- */

function selectTab(name) {
  for (const tab of document.querySelectorAll(".tab")) {
    const selected = tab.id === `tab-${name}`;
    tab.setAttribute("aria-selected", String(selected));
    $(`#${tab.getAttribute("aria-controls")}`).hidden = !selected;
  }
  clearInterval(state.opsTimer);
  if (name === "mercado") {
    if (!state.marketLoaded) loadMarket();
    setTimeout(() => state.maps.market && state.maps.market.invalidateSize(), 50);
  }
  if (name === "operacion") {
    loadOps();
    state.opsTimer = setInterval(loadOps, OPS_REFRESH_MS);
  }
  if (name === "estimar") {
    setTimeout(() => state.maps.estimate && state.maps.estimate.invalidateSize(), 50);
  }
  history.replaceState(null, "", `#${name}`);
}

/* ---------- estado del servicio (cabecera) ---------- */

async function loadHealth() {
  const pill = $("#service-status");
  const result = await api("GET", "/health");
  state.health = result.data;
  if (!result.data || !result.data.status) {
    pill.className = "pill pill-error";
    pill.textContent = "Sin conexión con la API";
    return;
  }
  const h = result.data;
  const labels = { ok: "Servicio OK", degraded: "Servicio degradado", error: "Servicio caído" };
  pill.className = `pill ${{ ok: "pill-ok", degraded: "pill-warn", error: "pill-error" }[h.status]}`;
  pill.textContent = `${labels[h.status]} · modelo v${h.modelo_version} · IA: ${h.ai_provider}`;
  const providerNote = document.querySelectorAll(".active-provider");
  providerNote.forEach((el) => { el.textContent = h.ai_provider; });
}

/* ---------- 1 · estimar precio ---------- */

function makeMap(elementId, options = {}) {
  const element = document.getElementById(elementId);
  if (!window.L) {
    element.classList.add("map-off");
    element.textContent = "Mapa no disponible (sin conexión con la CDN de Leaflet).";
    return null;
  }
  const map = L.map(element, { preferCanvas: true, scrollWheelZoom: false, ...options }).setView(MADRID, 12);
  // Teselas de OpenStreetMap (en gris por CSS, para que resalten los puntos de color)
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    maxZoom: 19,
  }).addTo(map);
  return map;
}

async function loadCatalog() {
  const result = await api("GET", "/catalog");
  if (!result.ok) {
    showError($("#estimate-error"), "No se pudo cargar el catálogo de barrios: " + apiErrorText(result));
    return;
  }
  state.catalog = result.data;
  // Barrios agrupados por distrito
  const byDistrict = {};
  for (const b of state.catalog.barrios) (byDistrict[b.distrito] ||= []).push(b);
  $("#f-barrio").innerHTML = Object.keys(byDistrict).sort().map((district) =>
    `<optgroup label="${esc(district)}">${byDistrict[district].map((b) =>
      `<option value="${esc(b.barrio)}">${esc(b.barrio)}</option>`).join("")}</optgroup>`).join("");
  $("#f-barrio").value = "Sol";
  $("#f-amenities").value = state.catalog.n_servicios_mediana;
  const top = state.catalog.servicios.slice(0, 4).map((s) => `${s.nombre} (${Math.round(s.frecuencia * 100)} %)`);
  $("#amenities-hint").textContent = `Cuenta todos los de tu anuncio. Mediana en Madrid: ${state.catalog.n_servicios_mediana}. Los más comunes: ${top.join(", ")}.`;
  fillPropertyTypes();
  onBarrioChange();
}

function fillPropertyTypes() {
  const room = $("#f-room").value;
  const types = (state.catalog?.tipos_inmueble || []).filter((t) => t.room_type === room);
  $("#f-property").innerHTML = `<option value="">No lo sé</option>` +
    types.map((t) => `<option value="${esc(t.property_type)}">${esc(t.property_type)}</option>`).join("");
  if (types.length) $("#f-property").value = types[0].property_type;
}

function currentBarrio() {
  return state.catalog?.barrios.find((b) => b.barrio === $("#f-barrio").value) || null;
}

function onBarrioChange() {
  const barrio = currentBarrio();
  if (!barrio) return;
  setLocation(barrio.latitud, barrio.longitud, 14);
}

function setLocation(lat, lon, zoom) {
  state.location = { lat, lon };
  const map = state.maps.estimate;
  if (!map) return;
  if (!state.estimateMarker) state.estimateMarker = L.marker([lat, lon]).addTo(map);
  state.estimateMarker.setLatLng([lat, lon]);
  if (zoom) map.setView([lat, lon], zoom);
}

function optionalNumber(selector) {
  const value = $(selector).value.trim();
  return value === "" ? undefined : Number(value);
}

function buildListing() {
  const barrio = currentBarrio();
  const listing = {
    id: "formulario-web",
    latitude: Number(state.location.lat.toFixed(5)),
    longitude: Number(state.location.lon.toFixed(5)),
    room_type: $("#f-room").value,
    accommodates: Number($("#f-guests").value),
    neighbourhood_cleansed: barrio?.barrio,
    neighbourhood_group_cleansed: barrio?.distrito,
    property_type: $("#f-property").value || undefined,
    bedrooms: optionalNumber("#f-bedrooms"),
    beds: optionalNumber("#f-beds"),
    bathrooms: optionalNumber("#f-baths"),
    minimum_nights: optionalNumber("#f-minnights"),
    n_amenities: optionalNumber("#f-amenities"),
    review_scores_rating: optionalNumber("#f-rating"),
    number_of_reviews: optionalNumber("#f-nreviews"),
    host_is_superhost: $("#f-superhost").checked,
  };
  // Fuera los campos vacíos: el modelo los imputa
  return Object.fromEntries(Object.entries(listing).filter(([, v]) => v !== undefined && !Number.isNaN(v)));
}

async function onEstimate(event) {
  event.preventDefault();
  const button = $("#estimate-btn");
  showError($("#estimate-error"), "");
  button.disabled = true;
  button.textContent = "Estimando…";
  const listing = buildListing();
  const result = await api("POST", "/predict", listing);
  button.disabled = false;
  button.textContent = "Estimar precio";
  if (!result.ok) {
    showError($("#estimate-error"), apiErrorText(result));
    return;
  }
  state.lastListing = listing;
  const price = result.data.predicciones[0].precio_estimado;
  const barrio = currentBarrio();
  const mae = state.metricsMae;
  $("#estimate-result").innerHTML = `
    <h2>Precio estimado</h2>
    <p class="big">${money(price)} <small>por noche</small></p>
    <dl class="kv">
      <dt>Error medio del modelo</dt><dd>${mae ? `± ${money(mae)} (MAE en test)` : "—"}</dd>
      ${barrio ? `<dt>Mediana en ${esc(barrio.barrio)}</dt><dd>${money(barrio.precio_mediano)} (${num(barrio.n_anuncios)} anuncios)</dd>` : ""}
      <dt>Mediana en Madrid</dt><dd>${money(state.catalog?.precio_mediano)}</dd>
      <dt>Ubicación</dt><dd>${num(listing.latitude, 4)}, ${num(listing.longitude, 4)}</dd>
    </dl>
    <p class="meta-line">Modelo v${esc(result.data.modelo_version)} · ${duration(result.ms)} · request_id ${esc(result.requestId)}</p>`;
  $("#compare-form").hidden = false;
  $("#compare-result").innerHTML = "";
}

async function onCompare(event) {
  event.preventDefault();
  const asking = Number($("#f-asking").value);
  if (!state.lastListing) return;
  if (!asking || asking <= 0) {
    showError($("#compare-error"), "Escribe tu precio por noche.");
    return;
  }
  const reviews = $("#f-reviews").value.split("\n").map((r) => r.trim()).filter(Boolean).slice(0, 5);
  const button = $("#compare-btn");
  showError($("#compare-error"), "");
  button.disabled = true;
  button.textContent = "Consultando a la IA…";
  const result = await api("POST", "/explain", {
    alojamiento: state.lastListing,
    precio_anunciado: asking,
    resenas: reviews,
  });
  button.disabled = false;
  button.textContent = "Comparar y explicar con IA";
  if (!result.ok) {
    showError($("#compare-error"), apiErrorText(result));
    return;
  }
  const d = result.data;
  const relation = d.desviacion > 0 ? "por encima de" : d.desviacion < 0 ? "por debajo de" : "igual que";
  $("#compare-result").innerHTML = `
    <div class="verdict">
      <strong>${signedMoney(d.desviacion)}</strong> ${relation} lo estimado (${money(d.precio_estimado, true)}).
      <dl class="kv">
        <dt>Sentimiento de las reseñas</dt><dd>${sentimentText(d.sentimiento)}${d.n_resenas ? ` · ${d.n_resenas} analizadas` : ""}</dd>
      </dl>
      <p class="quote">${esc(d.explicacion)}</p>
      <p class="meta-line"><span class="badge">${esc(d.provider)} · ${esc(d.model)}</span> ${duration(d.latency_ms)} · request_id ${esc(d.request_id)}</p>
    </div>`;
}

/* ---------- 2 · mercado ---------- */

async function loadMarket() {
  state.marketLoaded = true;
  const [market, outliers] = await Promise.all([api("GET", "/market"), api("GET", "/outliers?top_n=20")]);
  if (!market.ok || !outliers.ok) {
    $("#run-banner").textContent = "No hay ninguna ejecución del pipeline disponible: " + apiErrorText(market.ok ? outliers : market);
    state.marketLoaded = false;
    return;
  }
  const run = market.data.ejecucion;
  const origin = run.origen === "demo" ? "instantánea versionada en el repositorio" : "ejecución local (reports/)";
  $("#run-banner").innerHTML = `Ejecución del pipeline del <strong>${esc(dateTime(run.generado_en))}</strong> ·
    ${num(run.filas_predichas)} anuncios · IA: <strong>${esc(run.ai_provider)}</strong> (${esc(run.ai_chat_model)}) ·
    ${num(run.ai_llamadas)} llamadas, ${num(run.ai_errores)} errores · ${esc(origin)}`;
  const s = market.data.resumen;
  $("#market-tiles").innerHTML = [
    tile(num(s.alojamientos), "anuncios con precio estimado"),
    tile(money(s.desviacion_abs_mediana), "desviación absoluta mediana"),
    tile(`${num(s.por_encima)} / ${num(s.por_debajo)}`, "por encima / por debajo de lo estimado"),
    tile(`${money(s.precio_mediano)} / ${money(s.estimado_mediano)}`, "mediana anunciada / estimada"),
  ].join("");
  state.outliers = outliers.data.alojamientos;
  renderMarketMap(market.data.alojamientos, new Set(state.outliers.map((o) => o.id)));
  renderOutliersTable();
  renderDistricts(market.data.distritos);
}

function tile(value, label) {
  return `<div class="tile"><div class="value">${value}</div><div class="label">${esc(label)}</div></div>`;
}

function renderMarketMap(points, outlierIds) {
  $("#map-legend").innerHTML = DEVIATION_BINS.map((b) =>
    `<span><span class="swatch" style="background:${cssVar(b.color)}"></span>${esc(b.label)}</span>`).join("");
  const map = state.maps.market || (state.maps.market = makeMap("market-map"));
  if (!map) return;
  state.marketMarkers = {};
  // Primero los normales y después los más desviados, para que queden encima
  const ordered = [...points].sort((a, b) => outlierIds.has(a.id) - outlierIds.has(b.id));
  for (const p of ordered) {
    if (p.latitud == null || p.longitud == null) continue;
    const isOutlier = outlierIds.has(p.id);
    const marker = L.circleMarker([p.latitud, p.longitud], {
      radius: isOutlier ? 8 : 4.5,
      weight: isOutlier ? 2 : 1,
      color: isOutlier ? "#111111" : "#ffffff",
      fillColor: deviationColor(p.desviacion),
      fillOpacity: 0.9,
    }).addTo(map);
    marker.bindTooltip(
      `<strong>${esc(p.barrio)}</strong> · ${esc(roomName(p.tipo))}<br>` +
      `Anunciado ${money(p.precio, true)} · estimado ${money(p.precio_estimado, true)}<br>` +
      `Desviación ${signedMoney(p.desviacion)}`);
    marker.on("click", () => (isOutlier ? showOutlier(p.id) : showPoint(p)));
    state.marketMarkers[p.id] = marker;
  }
}

function renderOutliersTable() {
  $("#outliers-table tbody").innerHTML = state.outliers.map((o) => `
    <tr class="clickable" tabindex="0" data-id="${esc(o.id)}">
      <td>${esc(o.barrio)}</td><td>${esc(o.distrito)}</td>
      <td class="num">${money(o.precio, true)}</td><td class="num">${money(o.precio_estimado, true)}</td>
      <td class="num"><span class="swatch" style="background:${deviationColor(o.desviacion)}"></span>${signedMoney(o.desviacion)}</td>
      <td class="num">${o.sentimiento == null ? "—" : num(o.sentimiento, 2)}</td>
    </tr>`).join("");
  for (const row of document.querySelectorAll("#outliers-table tbody tr")) {
    row.addEventListener("click", () => showOutlier(row.dataset.id));
    row.addEventListener("keydown", (e) => { if (e.key === "Enter") showOutlier(row.dataset.id); });
  }
}

function renderDistricts(districts) {
  const maxAbs = Math.max(...districts.map((d) => Math.abs(d.desviacion_media)), 1);
  $("#districts-table tbody").innerHTML = districts.map((d) => {
    const width = (Math.abs(d.desviacion_media) / maxAbs) * 50;
    const side = d.desviacion_media >= 0 ? `left:50%;border-radius:0 4px 4px 0` : `right:50%;border-radius:4px 0 0 4px`;
    return `<tr>
      <td>${esc(d.distrito)}</td><td class="num">${num(d.alojamientos)}</td>
      <td class="num">${money(d.precio_mediano)}</td><td class="num">${money(d.estimado_mediano)}</td>
      <td title="${esc(signedMoney(d.desviacion_media))}"><div class="dev-cell"><div class="dev-bar"><span style="${side};width:${width}%;background:${deviationColor(d.desviacion_media)}"></span></div>
        <span class="dev-value">${signedMoney(d.desviacion_media)}</span></div></td>
    </tr>`;
  }).join("");
}

function highlightRow(id) {
  for (const row of document.querySelectorAll("#outliers-table tbody tr")) {
    row.classList.toggle("selected", row.dataset.id === id);
  }
}

function showPoint(p) {
  highlightRow(null);
  $("#outlier-detail").innerHTML = `
    <h2>${esc(p.barrio)} <span class="note">${esc(p.distrito)}</span></h2>
    <dl class="kv">
      <dt>Tipo</dt><dd>${esc(roomName(p.tipo))} · ${num(p.capacidad)} huéspedes</dd>
      <dt>Anunciado</dt><dd>${money(p.precio, true)}</dd>
      <dt>Estimado</dt><dd>${money(p.precio_estimado, true)}</dd>
      <dt>Desviación</dt><dd>${signedMoney(p.desviacion)}</dd>
    </dl>
    <p class="note">No está entre los 20 más desviados: la IA solo se usa con esos.</p>`;
}

function showOutlier(id) {
  const o = state.outliers.find((x) => x.id === id);
  if (!o) return;
  highlightRow(id);
  const marker = state.marketMarkers?.[id];
  if (marker && state.maps.market) state.maps.market.setView(marker.getLatLng(), 14);
  const provider = state.health?.ai_provider || "—";
  $("#outlier-detail").innerHTML = `
    <h2>${esc(o.barrio)} <span class="note">${esc(o.distrito)}</span></h2>
    <dl class="kv">
      <dt>Tipo</dt><dd>${esc(roomName(o.tipo))} · ${num(o.capacidad)} huéspedes</dd>
      <dt>Valoración</dt><dd>${o.valoracion == null ? "—" : num(o.valoracion, 2)}</dd>
      <dt>Anunciado</dt><dd>${money(o.precio, true)}</dd>
      <dt>Estimado</dt><dd>${money(o.precio_estimado, true)}</dd>
      <dt>Desviación</dt><dd><strong>${signedMoney(o.desviacion)}</strong></dd>
      <dt>Sentimiento</dt><dd>${sentimentText(o.sentimiento)}${o.n_resenas ? ` · ${num(o.n_resenas)} reseñas` : ""}</dd>
    </dl>
    <h3>Explicación del LLM en la ejecución</h3>
    ${o.explicacion ? `<p class="quote">${esc(o.explicacion)}</p>
      <p class="meta-line"><span class="badge">${esc(o.provider)} · ${esc(o.model)}</span></p>` : `<p class="empty">Sin explicación (la IA falló o se desactivó en esa ejecución).</p>`}
    <button class="btn btn-small" id="live-explain">Explicar ahora en vivo (proveedor activo: ${esc(provider)})</button>
    <p class="error" id="live-error" hidden></p>
    <div id="live-result"></div>`;
  $("#live-explain").addEventListener("click", () => explainLive(o.id));
}

async function explainLive(id) {
  const button = $("#live-explain");
  button.disabled = true;
  button.textContent = "Consultando a la IA…";
  const result = await api("POST", `/outliers/${encodeURIComponent(id)}/explain`);
  button.disabled = false;
  button.textContent = "Explicar de nuevo";
  if (!result.ok) {
    showError($("#live-error"), apiErrorText(result));
    return;
  }
  const d = result.data;
  $("#live-result").innerHTML = `
    <h3>En vivo</h3>
    <p class="quote">${esc(d.explicacion)}</p>
    <p class="meta-line"><span class="badge">${esc(d.provider)} · ${esc(d.model)}</span>
      sentimiento ${sentimentText(d.sentimiento)} · ${duration(d.latency_ms)} · request_id ${esc(d.request_id)}</p>`;
}

/* ---------- 3 · operación ---------- */

function renderBars(container, items, format) {
  // Barras horizontales de una sola serie; la destacada en el color pleno
  const max = Math.max(...items.map((i) => i.value), 0) || 1;
  container.innerHTML = items.map((i) => `
    <div class="bar-row" title="${esc(i.label)}: ${esc(format(i.value))}">
      <span class="bar-label">${esc(i.label)}</span>
      <span class="bar-track"><span class="bar ${i.highlight ? "highlight" : ""}" style="display:block;width:${(i.value / max) * 100}%"></span></span>
      <span class="bar-value">${esc(format(i.value))}</span>
    </div>`).join("");
}

async function loadOps() {
  const [health, metrics, logs] = await Promise.all([
    api("GET", "/health"), api("GET", "/metrics"), api("GET", "/logs?limit=60"),
  ]);
  if (health.data?.checks) {
    $("#health-checks").innerHTML = Object.entries(health.data.checks).map(([key, check]) => `
      <div class="tile">
        <div class="status ${check.ok ? "status-ok" : "status-fail"}">${check.ok ? "✓ Correcto" : "✕ Fallo"}</div>
        <div class="label"><strong>${esc(CHECK_NAMES[key] || key)}</strong> · ${esc(check.detalle)}</div>
      </div>`).join("");
  }
  if (metrics.ok) renderMetrics(metrics.data);
  if (logs.ok) {
    $("#logs").innerHTML = logs.data.lineas.map((l) =>
      `<li><span class="lvl lvl-${esc(l.nivel)}">${esc(l.nivel)}</span>${esc(l.ts.slice(11, 19))} ${esc(l.mensaje)}</li>`).join("") ||
      `<li>Sin líneas todavía.</li>`;
    $("#logs-updated").textContent = `actualizado ${new Date().toLocaleTimeString("es-ES")}`;
  }
}

function renderMetrics(m) {
  const api_ = m.api;
  $("#api-tiles").innerHTML = [
    tile(num(api_.peticiones), "peticiones"),
    tile(num(api_.errores_5xx), "errores 5xx"),
    tile(`${num(api_.uptime_s / 60, 1)} min`, "en marcha"),
  ].join("");
  $("#routes-table tbody").innerHTML = api_.rutas.map((r) => `
    <tr><td><code>${esc(r.ruta)}</code></td><td class="num">${num(r.peticiones)}</td>
    <td class="num">${num(r.errores_4xx)}</td><td class="num">${num(r.errores_5xx)}</td>
    <td class="num">${num(r.p50_ms, 1)}</td><td class="num">${num(r.p95_ms, 1)}</td></tr>`).join("");

  const model = m.modelo;
  const mm = model.metricas;
  if (mm) {
    state.metricsMae = mm.modelo.mae;
    $("#model-meta").textContent = `v${model.version} · entrenado el ${dateTime(model.entrenado_en)} con ${num(model.n_filas)} anuncios · ` +
      `${model.n_variables} variables · R² ${num(mm.modelo.r2, 2)} · validación cruzada ${money(mm.cv_mae_media, true)} ± ${money(mm.cv_mae_desviacion, true)}`;
    renderBars($("#model-bars"), [
      { label: "Gradient boosting", value: mm.modelo.mae, highlight: true },
      { label: "Ridge", value: mm.baseline_ridge.mae },
      { label: "Mediana", value: mm.baseline_mediana.mae },
    ], (v) => money(v, true));
    renderBars($("#range-bars"), (mm.analisis_error?.por_tramo_precio || []).map((t) => ({
      label: `${t.tramo} (${num(t.n)})`, value: t.mae,
    })), (v) => money(v, true));
  }
  const run = m.ejecucion;
  if (run) {
    $("#run-meta").textContent = `${dateTime(run.generado_en)} · ${num(run.filas_predichas)} anuncios · IA ${run.ai_provider} (${run.ai_chat_model}): ` +
      `${num(run.ai_llamadas)} llamadas, ${num(run.ai_errores)} errores · origen: ${run.origen}`;
    renderBars($("#stage-bars"), Object.entries(run.duracion || {})
      .filter(([k]) => k !== "total_s")
      .map(([k, v]) => ({ label: STAGE_NAMES[k] || k, value: v, highlight: k === "ia_s" })),
    (v) => `${num(v, v < 1 ? 2 : 0)} s`);
  }
}

/* ---------- arranque ---------- */

async function preloadModelMae() {
  // El MAE del modelo acompaña a cada estimación como margen de error orientativo
  const result = await api("GET", "/metrics");
  if (result.ok && result.data.modelo.metricas) state.metricsMae = result.data.modelo.metricas.modelo.mae;
}

function init() {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => selectTab(tab.id.replace("tab-", "")));
  }
  $("#estimate-form").addEventListener("submit", onEstimate);
  $("#compare-form").addEventListener("submit", onCompare);
  $("#f-barrio").addEventListener("change", onBarrioChange);
  $("#f-room").addEventListener("change", fillPropertyTypes);

  state.maps.estimate = makeMap("estimate-map");
  if (state.maps.estimate) {
    state.maps.estimate.on("click", (e) => setLocation(e.latlng.lat, e.latlng.lng));
  }
  loadHealth();
  setInterval(loadHealth, HEALTH_REFRESH_MS);
  loadCatalog();
  preloadModelMae();

  const initial = location.hash.replace("#", "");
  if (["mercado", "operacion"].includes(initial)) selectTab(initial);
}

document.addEventListener("DOMContentLoaded", init);
