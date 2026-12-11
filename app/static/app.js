/* ==========================================================================
   MediCare AI Oncology Center — Online Hospital Frontend Engine (DA2 v2.0)
   Login/OTP/CoreAuth SSO + 6 Clinical Tabs + Live SVM RBF Explainability
   ========================================================================== */

(() => {
  "use strict";

  const THEME_KEY = "medicare_theme_v1";
  const TAB_ORDER = ["lobby", "diagnosis", "analytics", "consult", "records", "model"];
  const $ = (id) => document.getElementById(id);

  // Wisconsin Malignant mean baselines for the 6-biomarker Radar comparison
  const MALIGNANT_RADAR_MEANS = {
    "mean radius": 17.46,
    "mean texture": 21.60,
    "mean area": 978.38,
    "mean compactness": 0.1452,
    "mean concavity": 0.1608,
    "mean concave points": 0.0880,
  };

  const RADAR_KEYS = [
    { key: "mean radius", label: "Bán kính", cap: 24 },
    { key: "mean texture", label: "Kết cấu", cap: 30 },
    { key: "mean area", label: "Diện tích", cap: 1600 },
    { key: "mean compactness", label: "Độ đặc", cap: 0.28 },
    { key: "mean concavity", label: "Độ lõm", cap: 0.30 },
    { key: "mean concave points", label: "Điểm lõm", cap: 0.16 },
  ];

  const state = {
    page: document.body.dataset.page || "login",
    theme: document.documentElement.getAttribute("data-theme") || "light",
    activeTab: "lobby",
    activeFeatGroup: "mean",
    user: null,
    metadata: null,
    presets: [],
    featureNames: [],
    featureViLabels: {},
    benignRefStats: {},
    doctors: [],
    records: [],
    appointments: [],
    stats: null,
    features: {},
    activePresetId: "",
    lastResult: null,
    lastSavedCaseCode: "",
    selectedDoctorId: "doc-lan-anh",
    anomalyChart: null,
    radarChart: null,
    toastTimer: null,
    lastForgotEmail: "",
    lastOtp: "",
  };

  /* ------------------------------------------------------------------------
     Core Helpers
     ------------------------------------------------------------------------ */

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatDateShort(iso) {
    if (!iso) return "--";
    try {
      return new Date(iso).toLocaleString("vi-VN", {
        day: "2-digit",
        month: "2-digit",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch (_) {
      return String(iso).slice(0, 16);
    }
  }

  function showToast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  function getCssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: {
        Accept: "application/json",
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
      ...options,
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail = typeof data?.detail === "string" ? data.detail : JSON.stringify(data?.detail || `HTTP ${res.status}`);
      throw new Error(detail);
    }
    return data;
  }

  function applyTheme(theme) {
    state.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    try {
      localStorage.setItem(THEME_KEY, state.theme);
    } catch (_) {}
    $("iconSun")?.classList.toggle("hidden", state.theme === "dark");
    $("iconMoon")?.classList.toggle("hidden", state.theme !== "dark");
    if (state.lastResult) renderAnomalyChart(state.lastResult.top_anomalies || []);
    if (state.activeTab === "analytics") renderBiomarkerRadar();
  }

  function tierMeta(tier) {
    if (tier === "high") return { cls: "risk-high", label: "Nguy cơ cao", color: getCssVar("--risk-high") || "#d12c38" };
    if (tier === "borderline") return { cls: "risk-mid", label: "Vùng xám · Theo dõi", color: getCssVar("--risk-mid") || "#ca8a04" };
    return { cls: "risk-low", label: "Lành tính · Nguy cơ thấp", color: getCssVar("--risk-low") || "#16a34a" };
  }

  /* ------------------------------------------------------------------------
     LOGIN PAGE CONTROLLER (/login)
     ------------------------------------------------------------------------ */

  function initLoginPage() {
    const errBox = $("authErrorBox");
    const okBox = $("authSuccessBox");

    function clearAlerts() {
      errBox?.classList.add("hidden");
      okBox?.classList.add("hidden");
    }
    function showErr(msg) {
      okBox?.classList.add("hidden");
      if (errBox) {
        errBox.textContent = msg;
        errBox.classList.remove("hidden");
      }
    }
    function showOk(msg) {
      errBox?.classList.add("hidden");
      if (okBox) {
        okBox.textContent = msg;
        okBox.classList.remove("hidden");
      }
    }

    function setAuthView(mode) {
      clearAlerts();
      $("loginForm")?.classList.toggle("hidden", mode !== "login");
      $("registerForm")?.classList.toggle("hidden", mode !== "register");
      $("forgotPanel")?.classList.toggle("hidden", mode !== "forgot");
      $("authModeTabs")?.classList.toggle("hidden", mode === "forgot");
      document.querySelectorAll("[data-auth-mode]").forEach((b) => {
        const act = b.dataset.authMode === mode;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", String(act));
      });
    }

    // Check SSO error query string
    const params = new URLSearchParams(window.location.search);
    if (params.get("sso_error")) {
      showErr(`Lỗi liên thông CoreAuth SSO: ${params.get("sso_error")}`);
    }

    // Check live model health
    apiJson("/health")
      .then((h) => {
        const pill = $("loginModelHealth");
        if (pill && h?.model_loaded) {
          pill.innerHTML = `<span class="status-dot"></span><span>SVM RBF v${escapeHtml(h.model_version)} · Sẵn sàng</span>`;
        }
      })
      .catch(() => {});

    document.querySelectorAll("[data-auth-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setAuthView(btn.dataset.authMode));
    });

    $("openForgotBtn")?.addEventListener("click", () => {
      setAuthView("forgot");
      if ($("forgotEmail") && $("loginEmail")?.value) $("forgotEmail").value = $("loginEmail").value;
    });
    $("backToLoginBtn")?.addEventListener("click", () => setAuthView("login"));

    $("fillDoctorBtn")?.addEventListener("click", () => {
      if ($("loginEmail")) $("loginEmail").value = "bacsi@medicare-ai.vn";
      if ($("loginPassword")) $("loginPassword").value = "Doctor@2026!";
      showToast("Đã điền sẵn tài khoản Bác sĩ chuyên khoa!");
    });

    $("fillPatientBtn")?.addEventListener("click", () => {
      if ($("loginEmail")) $("loginEmail").value = "benhnhan@medicare-ai.vn";
      if ($("loginPassword")) $("loginPassword").value = "Patient@2026!";
      showToast("Đã điền sẵn tài khoản Bệnh nhân mẫu!");
    });

    $("loginForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAlerts();
      const btn = $("loginSubmitBtn");
      if (btn) btn.disabled = true;
      try {
        await apiJson("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            email: $("loginEmail").value.trim(),
            password: $("loginPassword").value,
          }),
        });
        window.location.href = "/";
      } catch (err) {
        showErr(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    $("registerForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAlerts();
      const btn = $("registerSubmitBtn");
      if (btn) btn.disabled = true;
      try {
        await apiJson("/api/auth/register", {
          method: "POST",
          body: JSON.stringify({
            full_name: $("regName").value.trim(),
            email: $("regEmail").value.trim(),
            role: $("regRole").value,
            password: $("regPassword").value,
          }),
        });
        window.location.href = "/";
      } catch (err) {
        showErr(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    $("forgotRequestForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAlerts();
      const email = $("forgotEmail").value.trim();
      state.lastForgotEmail = email;
      try {
        const res = await apiJson("/api/auth/forgot-password", {
          method: "POST",
          body: JSON.stringify({ email }),
        });
        showOk(res.message);
        $("resetPasswordForm")?.classList.remove("hidden");
        if (res.demo_code) {
          state.lastOtp = res.demo_code;
          if ($("forgotOtpVal")) $("forgotOtpVal").textContent = res.demo_code;
          $("forgotOtpBox")?.classList.remove("hidden");
        } else {
          $("forgotOtpBox")?.classList.add("hidden");
        }
      } catch (err) {
        showErr(err.message);
      }
    });

    $("autoFillOtpBtn")?.addEventListener("click", () => {
      if ($("resetCode") && state.lastOtp) $("resetCode").value = state.lastOtp;
    });

    $("resetPasswordForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAlerts();
      try {
        const res = await apiJson("/api/auth/reset-password", {
          method: "POST",
          body: JSON.stringify({
            email: state.lastForgotEmail || $("forgotEmail").value.trim(),
            code: $("resetCode").value.trim(),
            new_password: $("resetNewPassword").value,
          }),
        });
        setAuthView("login");
        if ($("loginEmail")) $("loginEmail").value = state.lastForgotEmail;
        showOk(res.message);
      } catch (err) {
        showErr(err.message);
      }
    });
  }

  /* ------------------------------------------------------------------------
     HOSPITAL PORTAL: SPRING-SLIDING 6 TABS
     ------------------------------------------------------------------------ */

  function positionTabSlider(btn) {
    const slider = $("hospTabSlider");
    if (!slider || !btn) return;
    slider.style.width = `${btn.offsetWidth}px`;
    slider.style.transform = `translateX(${btn.offsetLeft}px)`;
    slider.style.opacity = "1";
  }

  function switchTab(tabId) {
    if (!TAB_ORDER.includes(tabId)) tabId = "lobby";
    state.activeTab = tabId;

    let activeBtn = null;
    document.querySelectorAll("#hospTabRail .tab-btn").forEach((b) => {
      const act = b.dataset.tab === tabId;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", String(act));
      if (act) activeBtn = b;
    });
    if (activeBtn) {
      positionTabSlider(activeBtn);
      activeBtn.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
    }

    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.dataset.tabPanel === tabId);
    });

    if (tabId === "analytics") {
      syncSimSlidersFromFeatures();
      requestAnimationFrame(() => renderBiomarkerRadar());
    } else if (tabId === "records") {
      renderRecordsTable();
    } else if (tabId === "consult") {
      renderDoctorsGrid();
      renderAppointmentsTable();
    } else if (tabId === "model") {
      renderModelTab();
    }
  }

  /* ------------------------------------------------------------------------
     TAB 1: LOBBY RENDERER
     ------------------------------------------------------------------------ */

  function renderLobby() {
    const u = state.user;
    if (u) {
      const parts = u.full_name.trim().split(/\s+/);
      const initials = (parts[0]?.[0] || "U") + (parts.length > 1 ? parts[parts.length - 1][0] : "");
      if ($("userAvatar")) $("userAvatar").textContent = initials.toUpperCase();
      if ($("userDisplayName")) $("userDisplayName").textContent = u.full_name;
      if ($("userRoleBadge")) $("userRoleBadge").textContent = u.role === "doctor" ? "BÁC SĨ" : "BỆNH NHÂN";
      if ($("lobbyDeptTag")) $("lobbyDeptTag").textContent = u.department || "Khoa Ung bướu & Chẩn đoán AI";
      if ($("lobbyGreeting")) {
        $("lobbyGreeting").textContent =
          u.role === "doctor"
            ? `Xin chào ${u.full_name} — Bàn làm việc Chẩn đoán AI`
            : `Xin chào ${u.full_name} — Cổng Chăm sóc & Sàng lọc Sớm`;
      }
    }

    const s = state.stats || {};
    if ($("kpiTotalRecords")) $("kpiTotalRecords").textContent = String(s.total_records ?? 0);
    if ($("kpiHighRisk")) $("kpiHighRisk").textContent = String(s.high_risk_count ?? 0);
    if ($("kpiBenign")) $("kpiBenign").textContent = String(s.benign_count ?? 0);
    if ($("kpiAppointments")) $("kpiAppointments").textContent = String(s.upcoming_appointments ?? 0);
    if ($("lobbyModelBadge") && state.metadata) {
      $("lobbyModelBadge").textContent = `SVM RBF v${state.metadata.model_version} · Ready`;
    }

    const recBox = $("lobbyRecentRecords");
    if (recBox) {
      const top = state.records.slice(0, 4);
      if (!top.length) {
        recBox.className = "empty-mini";
        recBox.textContent = "Chưa có hồ sơ sàng lọc nào được lưu. Mở Phòng Chẩn đoán AI để chạy mẫu đầu tiên!";
      } else {
        recBox.className = "stat-rows";
        recBox.innerHTML = top
          .map((r) => {
            const tm = tierMeta(r.risk_tier);
            return `
              <div class="stat-row" style="cursor:pointer" data-open-record="${escapeHtml(r.id)}">
                <div>
                  <strong><code>${escapeHtml(r.case_code)}</code></strong>
                  <div class="panel-sub" style="margin:2px 0 0">${escapeHtml(formatDateShort(r.created_at))}</div>
                </div>
                <span class="risk-pill ${tm.cls}">${(r.probability_malignant * 100).toFixed(1)}% · ${tm.label}</span>
              </div>
            `;
          })
          .join("");
        recBox.querySelectorAll("[data-open-record]").forEach((row) => {
          row.addEventListener("click", () => openRecordModal(row.dataset.openRecord));
        });
      }
    }

    const apptBox = $("lobbyRecentAppts");
    if (apptBox) {
      const topA = state.appointments.filter((a) => a.status === "confirmed").slice(0, 4);
      if (!topA.length) {
        apptBox.className = "empty-mini";
        apptBox.textContent = "Chưa có lịch hẹn bác sĩ nào. Bạn có thể đặt lịch tư vấn trực tuyến ngay ở Tab 4!";
      } else {
        apptBox.className = "stat-rows";
        apptBox.innerHTML = topA
          .map(
            (a) => `
            <div class="stat-row">
              <div>
                <strong>${escapeHtml(a.doctor_name)}</strong>
                <div class="panel-sub" style="margin:2px 0 0">${escapeHtml(a.consult_type)} · ${escapeHtml(a.slot_date)} lúc ${escapeHtml(a.slot_time)}</div>
              </div>
              <span class="risk-pill risk-low">${escapeHtml(a.booking_code)}</span>
            </div>
          `
          )
          .join("");
      }
    }
  }

  /* ------------------------------------------------------------------------
     TAB 2: 30-FEATURE DIAGNOSTIC COCKPIT, SVG GAUGE & Z-SCORE EXPLAINABILITY
     ------------------------------------------------------------------------ */

  function featuresForGroup(group) {
    return state.featureNames.filter((name) => {
      if (group === "mean") return name.startsWith("mean ");
      if (group === "error") return name.endsWith(" error");
      return name.startsWith("worst ");
    });
  }

  function renderPresetStrip() {
    const strip = $("presetStrip");
    if (!strip) return;
    strip.innerHTML = state.presets
      .map(
        (p) => `
        <button type="button" class="preset-btn ${p.id === state.activePresetId ? "active" : ""}" data-preset-id="${escapeHtml(p.id)}">
          ${escapeHtml(p.label)}
        </button>
      `
      )
      .join("");

    strip.querySelectorAll("[data-preset-id]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.presetId, true));
    });
  }

  function applyPreset(presetId, autoRun = false) {
    const p = state.presets.find((x) => x.id === presetId) || state.presets[0];
    if (!p) return;
    state.activePresetId = p.id;
    state.features = { ...p.features };
    if ($("presetSummaryText")) $("presetSummaryText").textContent = p.summary;
    renderPresetStrip();
    renderFeatureInputs();
    if (autoRun) runScreening(false);
  }

  function renderFeatureInputs() {
    const grid = $("featuresGrid");
    if (!grid) return;
    const names = featuresForGroup(state.activeFeatGroup);
    grid.innerHTML = names
      .map((name) => {
        const val = state.features[name] ?? 0;
        const ref = state.benignRefStats[name];
        const refStr = ref ? `TB lành: ${ref.mean}` : "";
        const vi = state.featureViLabels[name] || name;
        return `
          <div class="feat-item">
            <div class="feat-item-head">
              <label for="feat_${escapeHtml(name)}">${escapeHtml(vi)}</label>
              <span class="feat-ref">${escapeHtml(refStr)}</span>
            </div>
            <input
              id="feat_${escapeHtml(name)}"
              type="number"
              step="any"
              data-feat-name="${escapeHtml(name)}"
              value="${escapeHtml(val)}"
            />
          </div>
        `;
      })
      .join("");

    grid.querySelectorAll("[data-feat-name]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const num = Number(inp.value);
        if (Number.isFinite(num)) {
          state.features[inp.dataset.featName] = num;
        }
      });
    });
  }

  function renderAnomalyChart(anomalies) {
    const canvas = $("anomalyBarChart");
    if (!canvas || typeof Chart === "undefined") return;

    const labels = anomalies.map((a) => a.label_vi.split("(")[0].trim());
    const values = anomalies.map((a) => a.z_score);
    const colors = values.map((z) =>
      z > 1.8 ? "rgba(212, 42, 62, 0.78)" : z > 0.8 ? "rgba(217, 119, 6, 0.78)" : "rgba(21, 128, 134, 0.78)"
    );
    const ink = getCssVar("--ink-primary") || "#142733";
    const text = getCssVar("--ink-secondary") || "#4f6573";
    const grid = getCssVar("--border-hairline") || "#d8e4e6";

    if (state.anomalyChart) state.anomalyChart.destroy();
    state.anomalyChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Độ lệch chuẩn Z-Score so với TB lành tính",
            data: values,
            backgroundColor: colors,
            borderRadius: 5,
            barPercentage: 0.72,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label(ctx) {
                const item = anomalies[ctx.dataIndex];
                return item ? `Giá trị: ${item.value} (TB lành: ${item.benign_mean}) · Z = ${item.z_score > 0 ? "+" : ""}${item.z_score}σ` : "";
              },
            },
          },
        },
        scales: {
          x: { grid: { color: grid }, ticks: { color: text, font: { family: "JetBrains Mono", size: 10.5 } } },
          y: { grid: { display: false }, ticks: { color: ink, font: { family: "Be Vietnam Pro", size: 11, weight: "600" } } },
        },
      },
    });
  }

  function renderScreeningResult(res) {
    state.lastResult = res;
    const malPct = (res.probability_malignant * 100);
    const benPct = (res.probability_benign * 100);
    const tm = tierMeta(res.risk_tier);

    // Animate semi-circular SVG gauge (total arc length ~301.6)
    const arc = $("riskGaugeArc");
    if (arc) {
      const offset = 301.6 * (1 - Math.min(1, Math.max(0, res.probability_malignant)));
      arc.style.strokeDashoffset = String(offset.toFixed(1));
      arc.style.stroke = tm.color;
    }
    if ($("gaugePctText")) $("gaugePctText").textContent = `${malPct.toFixed(1)}%`;
    if ($("probMalignantVal")) $("probMalignantVal").textContent = `${malPct.toFixed(2)}%`;
    if ($("probBenignVal")) $("probBenignVal").textContent = `${benPct.toFixed(2)}%`;

    const badge = $("resultBadge");
    if (badge) {
      badge.className = `risk-pill ${tm.cls}`;
      badge.textContent = tm.label;
    }

    const banner = $("verdictBanner");
    if (banner) {
      banner.className = `verdict-banner ${tm.cls}`;
      banner.textContent = res.verdict_title;
    }

    if ($("resultMetaSub")) {
      const codeStr = res.saved_record ? ` · Mã hồ sơ: ${res.saved_record.case_code}` : "";
      $("resultMetaSub").textContent = `SVM v${res.model_version} · Ngưỡng nhạy: ${(res.decision_threshold * 100).toFixed(0)}%${codeStr}`;
    }

    if ($("recList")) {
      $("recList").innerHTML = (res.recommendations || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    }

    renderAnomalyChart(res.top_anomalies || []);
    if (res.saved_record) {
      state.lastSavedCaseCode = res.saved_record.case_code;
    }
  }

  async function runScreening(saveRecord = false) {
    const runBtn = $("runScreenBtn");
    const saveBtn = $("saveScreenBtn");
    if (runBtn) runBtn.disabled = true;
    if (saveBtn) saveBtn.disabled = true;

    try {
      const threshold = Number($("thresholdSlider")?.value || 0.5);
      const notes = $("clinicalNotesInput")?.value || "";
      const res = await apiJson("/api/hospital/screen", {
        method: "POST",
        body: JSON.stringify({
          features: state.features,
          decision_threshold: threshold,
          save_record: saveRecord,
          clinical_notes: notes,
        }),
      });
      renderScreeningResult(res);
      if (saveRecord && res.saved_record) {
        showToast(`Đã lưu hồ sơ ẩn danh ${res.saved_record.case_code}!`);
        await refreshHospitalData();
      }
    } catch (err) {
      showToast(`Lỗi phân tích SVM: ${err.message}`);
    } finally {
      if (runBtn) runBtn.disabled = false;
      if (saveBtn) saveBtn.disabled = false;
    }
  }

  /* ------------------------------------------------------------------------
     TAB 3: BIOMARKER RADAR, SENSITIVITY SLIDERS & BATCH TRIAGE
     ------------------------------------------------------------------------ */

  function renderBiomarkerRadar() {
    const canvas = $("biomarkerRadarChart");
    if (!canvas || typeof Chart === "undefined") return;

    const currentData = RADAR_KEYS.map((k) => Math.min(130, ((state.features[k.key] || 0) / k.cap) * 100));
    const benignData = RADAR_KEYS.map((k) => Math.min(130, (((state.benignRefStats[k.key]?.mean || 0) / k.cap) * 100)));
    const malData = RADAR_KEYS.map((k) => Math.min(130, (((MALIGNANT_RADAR_MEANS[k.key] || 0) / k.cap) * 100)));

    const grid = getCssVar("--border-hairline") || "#d8e4e6";
    const ink = getCssVar("--ink-primary") || "#142733";
    const text = getCssVar("--ink-secondary") || "#4f6573";

    if (state.radarChart) state.radarChart.destroy();
    state.radarChart = new Chart(canvas, {
      type: "radar",
      data: {
        labels: RADAR_KEYS.map((k) => k.label),
        datasets: [
          {
            label: "Mẫu đang phân tích",
            data: currentData,
            borderColor: getCssVar("--accent-primary") || "#158086",
            backgroundColor: "rgba(21, 128, 134, 0.22)",
            borderWidth: 2.5,
            pointRadius: 3.5,
          },
          {
            label: "Chuẩn Lành tính TB",
            data: benignData,
            borderColor: getCssVar("--risk-low") || "#16a34a",
            backgroundColor: "transparent",
            borderDash: [4, 4],
            borderWidth: 1.8,
            pointRadius: 2,
          },
          {
            label: "Chuẩn Ác tính TB",
            data: malData,
            borderColor: getCssVar("--risk-high") || "#d12c38",
            backgroundColor: "transparent",
            borderDash: [4, 4],
            borderWidth: 1.8,
            pointRadius: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { color: text, font: { family: "Be Vietnam Pro", size: 11.5, weight: "600" } } },
        },
        scales: {
          r: {
            beginAtZero: true,
            suggestedMax: 100,
            grid: { color: grid },
            angleLines: { color: grid },
            pointLabels: { color: ink, font: { family: "Be Vietnam Pro", size: 11.5, weight: "700" } },
            ticks: { display: false },
          },
        },
      },
    });
  }

  function syncSimSlidersFromFeatures() {
    const wr = state.features["worst radius"] ?? 14;
    const wp = state.features["worst perimeter"] ?? 90;
    const wcp = state.features["worst concave points"] ?? 0.08;
    const mc = state.features["mean concavity"] ?? 0.06;

    if ($("simWorstRadius")) $("simWorstRadius").value = String(wr);
    if ($("simWorstPerimeter")) $("simWorstPerimeter").value = String(wp);
    if ($("simWorstConcavePts")) $("simWorstConcavePts").value = String(wcp);
    if ($("simMeanConcavity")) $("simMeanConcavity").value = String(mc);

    if ($("simWorstRadiusVal")) $("simWorstRadiusVal").textContent = Number(wr).toFixed(1);
    if ($("simWorstPerimeterVal")) $("simWorstPerimeterVal").textContent = Number(wp).toFixed(1);
    if ($("simWorstConcavePtsVal")) $("simWorstConcavePtsVal").textContent = Number(wcp).toFixed(3);
    if ($("simMeanConcavityVal")) $("simMeanConcavityVal").textContent = Number(mc).toFixed(3);
  }

  async function runSensitivityCheck() {
    const simFeatures = {
      ...state.features,
      "worst radius": Number($("simWorstRadius")?.value || 14),
      "worst perimeter": Number($("simWorstPerimeter")?.value || 90),
      "worst concave points": Number($("simWorstConcavePts")?.value || 0.08),
      "mean concavity": Number($("simMeanConcavity")?.value || 0.06),
    };
    const threshold = Number($("thresholdSlider")?.value || 0.5);
    try {
      const res = await apiJson("/api/hospital/screen", {
        method: "POST",
        body: JSON.stringify({ features: simFeatures, decision_threshold: threshold, save_record: false }),
      });
      const tm = tierMeta(res.risk_tier);
      const pct = (res.probability_malignant * 100).toFixed(1);
      const badge = $("simLiveBadge");
      if (badge) {
        badge.className = `risk-pill ${tm.cls}`;
        badge.textContent = `${pct}% Ác tính`;
      }
      if ($("simLiveSummary")) {
        $("simLiveSummary").innerHTML = `<strong>Kết quả SVM thực tế:</strong> Xác suất Ác tính = <code>${pct}%</code> · Lành tính = <code>${(res.probability_benign * 100).toFixed(1)}%</code> -> <strong>${escapeHtml(tm.label)}</strong>.`;
      }
    } catch (err) {
      showToast(`Lỗi mô phỏng SVM: ${err.message}`);
    }
  }

  async function runBatchTriage() {
    const tbody = $("batchTriageTbody");
    const btn = $("runBatchTriageBtn");
    if (!tbody || !state.presets.length) return;
    if (btn) btn.disabled = true;
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center">Đang chạy mô hình SVM trên 5 ca mẫu...</td></tr>`;

    try {
      const results = [];
      for (const p of state.presets) {
        const pred = await apiJson("/predict", {
          method: "POST",
          body: JSON.stringify({ features: p.features }),
        });
        results.push({ preset: p, pred });
      }
      results.sort((a, b) => b.pred.probability_malignant - a.pred.probability_malignant);

      tbody.innerHTML = results
        .map(({ preset, pred }) => {
          const mal = pred.probability_malignant * 100;
          const tier = mal >= 50 ? "high" : mal >= 25 ? "borderline" : "low";
          const tm = tierMeta(tier);
          return `
            <tr>
              <td><strong>${escapeHtml(preset.label)}</strong></td>
              <td><code>${escapeHtml(pred.predicted_label)}</code></td>
              <td><strong style="font-family:var(--font-mono);color:var(--risk-high)">${mal.toFixed(2)}%</strong></td>
              <td><span style="font-family:var(--font-mono)">${(pred.probability_benign * 100).toFixed(2)}%</span></td>
              <td><span class="risk-pill ${tm.cls}">${tm.label}</span></td>
              <td><button type="button" class="btn-secondary btn-sm" data-load-batch="${escapeHtml(preset.id)}">Mở phân tích</button></td>
            </tr>
          `;
        })
        .join("");

      tbody.querySelectorAll("[data-load-batch]").forEach((b) => {
        b.addEventListener("click", () => {
          applyPreset(b.dataset.loadBatch, true);
          switchTab("diagnosis");
        });
      });
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--risk-high)">Lỗi batch: ${escapeHtml(err.message)}</td></tr>`;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  /* ------------------------------------------------------------------------
     TAB 4: DOCTORS DIRECTORY & TELE-CONSULTATION BOOKING
     ------------------------------------------------------------------------ */

  function renderDoctorsGrid() {
    const grid = $("doctorsGrid");
    const sel = $("bookDoctorSelect");
    if (sel && !sel.options.length && state.doctors.length) {
      sel.innerHTML = state.doctors
        .map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)} — ${escapeHtml(d.specialty)}</option>`)
        .join("");
    }
    if (sel && state.selectedDoctorId) sel.value = state.selectedDoctorId;

    if (!grid) return;
    grid.innerHTML = state.doctors
      .map(
        (d) => `
        <div class="doctor-card ${d.id === state.selectedDoctorId ? "selected" : ""}" data-pick-doc="${escapeHtml(d.id)}">
          <div class="doc-head">
            <div class="doc-avatar">${escapeHtml(d.avatar_initials)}</div>
            <div>
              <strong>${escapeHtml(d.name)}</strong>
              <div class="panel-sub" style="margin:2px 0 0">${escapeHtml(d.title)}</div>
            </div>
          </div>
          <div class="panel-sub" style="margin:0">${escapeHtml(d.specialty)} · ${escapeHtml(d.experience)}</div>
          <div class="field-label-row">
            <span class="subtle-tag">${escapeHtml(d.badge)}</span>
            <span class="panel-sub" style="margin:0">${escapeHtml(d.schedule)}</span>
          </div>
        </div>
      `
      )
      .join("");

    grid.querySelectorAll("[data-pick-doc]").forEach((card) => {
      card.addEventListener("click", () => {
        state.selectedDoctorId = card.dataset.pickDoc;
        if ($("bookDoctorSelect")) $("bookDoctorSelect").value = state.selectedDoctorId;
        renderDoctorsGrid();
      });
    });
  }

  function renderAppointmentsTable() {
    const tbody = $("appointmentsTbody");
    if (!tbody) return;
    if (!state.appointments.length) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--ink-muted)">Chưa có lịch hẹn nào được đặt.</td></tr>`;
      return;
    }
    tbody.innerHTML = state.appointments
      .map(
        (a) => `
        <tr>
          <td><code>${escapeHtml(a.booking_code)}</code></td>
          <td>
            <strong>${escapeHtml(a.doctor_name)}</strong>
            <div class="panel-sub" style="margin:1px 0 0">${escapeHtml(a.specialty)}</div>
          </td>
          <td>${escapeHtml(a.consult_type)}</td>
          <td><code>${escapeHtml(a.slot_date)} ${escapeHtml(a.slot_time)}</code></td>
          <td>${a.case_code ? `<code>${escapeHtml(a.case_code)}</code>` : "--"}</td>
          <td>
            <span class="risk-pill ${a.status === "confirmed" ? "risk-low" : "risk-mid"}">
              ${a.status === "confirmed" ? "Đã xác nhận" : "Đã hủy"}
            </span>
          </td>
          <td>
            ${
              a.status === "confirmed"
                ? `<button type="button" class="btn-ghost btn-sm btn-danger" data-cancel-appt="${escapeHtml(a.id)}">Hủy lịch</button>`
                : "--"
            }
          </td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll("[data-cancel-appt]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await apiJson(`/api/hospital/appointments/${encodeURIComponent(btn.dataset.cancelAppt)}`, { method: "DELETE" });
          showToast("Đã hủy lịch hẹn.");
          await refreshHospitalData();
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  }

  /* ------------------------------------------------------------------------
     TAB 5: EHR SCREENING RECORDS & DETAIL MODAL
     ------------------------------------------------------------------------ */

  function renderRecordsTable() {
    const tbody = $("recordsTbody");
    if (!tbody) return;
    const q = ($("recordSearchInput")?.value || "").trim().toLowerCase();
    const tierF = $("recordTierFilter")?.value || "";

    const filtered = state.records.filter((r) => {
      if (tierF && r.risk_tier !== tierF) return false;
      if (q && !`${r.case_code} ${r.clinical_notes} ${r.predicted_label}`.toLowerCase().includes(q)) return false;
      return true;
    });

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--ink-muted)">Chưa có hồ sơ phù hợp. Hãy vào Tab 2 và bấm "Lưu vào Hồ sơ".</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((r) => {
        const tm = tierMeta(r.risk_tier);
        return `
          <tr>
            <td><strong><code>${escapeHtml(r.case_code)}</code></strong></td>
            <td>${escapeHtml(formatDateShort(r.created_at))}</td>
            <td><code>${escapeHtml(r.predicted_label)}</code></td>
            <td><strong style="font-family:var(--font-mono)">${(r.probability_malignant * 100).toFixed(1)}%</strong> / ${(r.decision_threshold * 100).toFixed(0)}%</td>
            <td><span class="risk-pill ${tm.cls}">${tm.label}</span></td>
            <td>${escapeHtml((r.clinical_notes || "--").slice(0, 48))}</td>
            <td>
              <div class="inline-actions">
                <button type="button" class="btn-primary btn-sm" data-view-rec="${escapeHtml(r.id)}">Phiếu KQ</button>
                <button type="button" class="btn-ghost btn-sm btn-danger" data-del-rec="${escapeHtml(r.id)}">Xóa</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("[data-view-rec]").forEach((btn) => {
      btn.addEventListener("click", () => openRecordModal(btn.dataset.viewRec));
    });
    tbody.querySelectorAll("[data-del-rec]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!window.confirm("Bạn chắc chắn muốn xóa hồ sơ sàng lọc này?")) return;
        try {
          await apiJson(`/api/hospital/records/${encodeURIComponent(btn.dataset.delRec)}`, { method: "DELETE" });
          showToast("Đã xóa hồ sơ.");
          await refreshHospitalData();
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  }

  function closeRecordModal() {
    $("recordModal")?.classList.add("hidden");
  }

  function openRecordModal(recordId) {
    const rec = state.records.find((r) => r.id === recordId);
    if (!rec) return;
    const modal = $("recordModal");
    const body = $("recordModalBody");
    const tm = tierMeta(rec.risk_tier);

    if ($("recordModalTitle")) $("recordModalTitle").textContent = `Phiếu Sàng Lọc ${rec.case_code}`;
    if ($("recordModalSub")) $("recordModalSub").textContent = `Ngày lưu: ${formatDateShort(rec.created_at)} · SVM v${rec.model_version}`;

    const anomList = (rec.top_anomalies || [])
      .slice(0, 6)
      .map(
        (a) => `<div class="stat-row"><dt>${escapeHtml(a.label_vi)}</dt><dd>${a.value} (Z = ${a.z_score > 0 ? "+" : ""}${a.z_score}σ)</dd></div>`
      )
      .join("");

    if (body) {
      body.innerHTML = `
        <div class="verdict-banner ${tm.cls}" style="margin:0">
          Ác tính: ${(rec.probability_malignant * 100).toFixed(2)}% · Lành tính: ${(rec.probability_benign * 100).toFixed(2)}% · ${tm.label}
        </div>
        <dl class="stat-rows">${anomList}</dl>
        <form id="modalNoteForm" class="auth-form">
          <div class="field-group">
            <label for="modalNoteInput">Ghi chú lâm sàng / Nhận xét của Bác sĩ</label>
            <textarea id="modalNoteInput" rows="3">${escapeHtml(rec.clinical_notes || "")}</textarea>
          </div>
          <div class="inline-actions" style="justify-content:space-between">
            <button type="button" class="btn-secondary btn-sm" id="modalReloadDiagBtn">Nạp lại vào Phòng Chẩn đoán</button>
            <div class="inline-actions">
              <button type="button" class="btn-ghost btn-sm" id="modalBookBtn">Đặt lịch Bác sĩ</button>
              <button type="submit" class="btn-primary btn-sm">Lưu ghi chú</button>
            </div>
          </div>
        </form>
      `;

      $("modalReloadDiagBtn")?.addEventListener("click", () => {
        state.features = { ...rec.features };
        if ($("thresholdSlider")) $("thresholdSlider").value = String(rec.decision_threshold);
        if ($("thresholdValLabel")) $("thresholdValLabel").textContent = `${rec.decision_threshold.toFixed(2)} (${Math.round(rec.decision_threshold * 100)}%)`;
        if ($("clinicalNotesInput")) $("clinicalNotesInput").value = rec.clinical_notes || "";
        renderFeatureInputs();
        closeRecordModal();
        switchTab("diagnosis");
        runScreening(false);
      });

      $("modalBookBtn")?.addEventListener("click", () => {
        if ($("bookCaseCode")) $("bookCaseCode").value = rec.case_code;
        closeRecordModal();
        switchTab("consult");
      });

      $("modalNoteForm")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await apiJson(`/api/hospital/records/${encodeURIComponent(rec.id)}`, {
            method: "PATCH",
            body: JSON.stringify({ clinical_notes: $("modalNoteInput").value }),
          });
          showToast("Đã cập nhật ghi chú y khoa!");
          closeRecordModal();
          await refreshHospitalData();
        } catch (err) {
          showToast(err.message);
        }
      });
    }

    modal?.classList.remove("hidden");
  }

  function exportRecordsCsv() {
    if (!state.records.length) {
      showToast("Chưa có hồ sơ sàng lọc nào để xuất.");
      return;
    }
    const lines = ["CASE_CODE,CREATED_AT,PREDICTED_LABEL,PROB_MALIGNANT,PROB_BENIGN,THRESHOLD,RISK_TIER,NOTES"];
    for (const r of state.records) {
      lines.push(
        [r.case_code, r.created_at, r.predicted_label, r.probability_malignant.toFixed(4), r.probability_benign.toFixed(4), r.decision_threshold, r.risk_tier, r.clinical_notes || ""]
          .map((v) => `"${String(v).replaceAll('"', '""')}"`)
          .join(",")
      );
    }
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medicare-ai-records-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("Đã xuất sổ hồ sơ sàng lọc (.csv)!");
  }

  /* ------------------------------------------------------------------------
     TAB 6: MODEL CARD & COREAUTH SSO STATUS
     ------------------------------------------------------------------------ */

  function renderModelTab() {
    const m = state.metadata || {};
    const s = state.stats || {};
    const u = state.user || {};

    if ($("modelMetaList")) {
      const bp = m.best_params || {};
      $("modelMetaList").innerHTML = `
        <div class="stat-row"><dt>Tên mô hình</dt><dd>${escapeHtml(m.model_name || "breast-cancer-svm-rbf")}</dd></div>
        <div class="stat-row"><dt>Phiên bản Artifact</dt><dd>${escapeHtml(m.model_version || "1.0.0")}</dd></div>
        <div class="stat-row"><dt>Kiến trúc Pipeline</dt><dd>StandardScaler + SVC (RBF)</dd></div>
        <div class="stat-row"><dt>Siêu tham số tốt nhất</dt><dd>${escapeHtml(JSON.stringify(bp))}</dd></div>
        <div class="stat-row"><dt>Phiên bản scikit-learn</dt><dd>${escapeHtml(m.sklearn_version || "--")}</dd></div>
        <div class="stat-row"><dt>Ánh xạ nhãn</dt><dd>0 = malignant · 1 = benign</dd></div>
      `;
    }

    if ($("ssoStatusBadge")) {
      $("ssoStatusBadge").textContent = s.sso_configured ? "CoreAuth SSO: ĐÃ KẾT NỐI" : "Chế độ Local + SSO Ready";
    }
    if ($("modelHubBtn") && s.coreauth_hub_url) $("modelHubBtn").href = s.coreauth_hub_url;
    if ($("coreAuthLink") && s.coreauth_hub_url) $("coreAuthLink").href = s.coreauth_hub_url;

    if ($("accountMetaList")) {
      $("accountMetaList").innerHTML = `
        <div class="stat-row"><dt>Tài khoản đang dùng</dt><dd>${escapeHtml(u.full_name || "--")}</dd></div>
        <div class="stat-row"><dt>Email</dt><dd>${escapeHtml(u.email || "--")}</dd></div>
        <div class="stat-row"><dt>Vai trò bệnh viện</dt><dd>${escapeHtml(u.role || "--")}</dd></div>
        <div class="stat-row"><dt>Nguồn xác thực</dt><dd>${escapeHtml(u.auth_provider || "local")}</dd></div>
        <div class="stat-row"><dt>CSDL riêng DA2</dt><dd><strong>${escapeHtml(s.db_engine || "SQLite Local")}</strong> · <code>${escapeHtml(s.db_host || "--")}</code></dd></div>
        <div class="stat-row"><dt>Xác thực API Model</dt><dd>${s.jwks_ready ? "RS256 JWKS (Stateless RAM)" : "Session Cookie"}</dd></div>
        <div class="stat-row"><dt>Cổng CoreAuth Hub</dt><dd>${escapeHtml(s.coreauth_hub_url || "--")}</dd></div>
        <div class="stat-row"><dt>Callback SSO</dt><dd><code>/auth/callback</code></dd></div>
      `;
    }

    if ($("all30FeatureChips")) {
      $("all30FeatureChips").innerHTML = state.featureNames
        .map((f, i) => `<span class="subtle-tag">${i + 1}. ${escapeHtml(f)}</span>`)
        .join("");
    }
  }

  /* ------------------------------------------------------------------------
     HOSPITAL PAGE BOOTSTRAP & EVENT WIRING
     ------------------------------------------------------------------------ */

  async function refreshHospitalData() {
    const [statsRes, recRes, apptRes] = await Promise.all([
      apiJson("/api/hospital/stats"),
      apiJson("/api/hospital/records"),
      apiJson("/api/hospital/appointments"),
    ]);
    state.stats = statsRes;
    state.records = recRes.records || [];
    state.appointments = apptRes.appointments || [];
    renderLobby();
    if (state.activeTab === "records") renderRecordsTable();
    if (state.activeTab === "consult") renderAppointmentsTable();
    if (state.activeTab === "model") renderModelTab();
  }

  async function initHospitalPage() {
    try {
      const me = await apiJson("/api/auth/me");
      if (!me.authenticated) {
        window.location.href = "/login";
        return;
      }
      state.user = me.user;

      const [metaRes, presetRes, docRes, statsRes, recRes, apptRes] = await Promise.all([
        apiJson("/metadata"),
        apiJson("/api/hospital/presets"),
        apiJson("/api/hospital/doctors"),
        apiJson("/api/hospital/stats"),
        apiJson("/api/hospital/records"),
        apiJson("/api/hospital/appointments"),
      ]);

      state.metadata = metaRes;
      state.presets = presetRes.presets || [];
      state.featureNames = presetRes.feature_names || metaRes.feature_names || [];
      state.featureViLabels = presetRes.feature_vi_labels || {};
      state.benignRefStats = presetRes.benign_ref_stats || {};
      state.doctors = docRes.doctors || [];
      state.stats = statsRes;
      state.records = recRes.records || [];
      state.appointments = apptRes.appointments || [];

      // Default booking date to tomorrow
      const tomorrow = new Date(Date.now() + 86400 * 1000).toISOString().slice(0, 10);
      if ($("bookDate")) $("bookDate").value = tomorrow;

      renderLobby();
      renderDoctorsGrid();
      renderAppointmentsTable();
      renderRecordsTable();
      renderModelTab();

      if (state.presets.length) {
        applyPreset(state.presets[0].id, false);
      }
    } catch (err) {
      showToast(`Không tải được dữ liệu Bệnh viện: ${err.message}`);
    }

    // Bind navigation & shortcuts
    document.querySelectorAll("#hospTabRail .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    window.addEventListener("resize", () => {
      const act = document.querySelector("#hospTabRail .tab-btn.active");
      if (act) positionTabSlider(act);
    });
    const firstBtn = document.querySelector("#hospTabRail .tab-btn.active");
    if (firstBtn) requestAnimationFrame(() => positionTabSlider(firstBtn));

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeRecordModal();
      const tag = (e.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      const idx = Number(e.key) - 1;
      if (idx >= 0 && idx < TAB_ORDER.length && !e.ctrlKey && !e.metaKey && !e.altKey) {
        switchTab(TAB_ORDER[idx]);
      }
    });

    // Quick jump buttons
    $("jumpDiagBtn")?.addEventListener("click", () => switchTab("diagnosis"));
    $("jumpConsultBtn")?.addEventListener("click", () => switchTab("consult"));
    $("lobbySeeRecordsBtn")?.addEventListener("click", () => switchTab("records"));
    $("lobbySeeApptsBtn")?.addEventListener("click", () => switchTab("consult"));

    // Feature subtabs
    document.querySelectorAll("[data-feat-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeFeatGroup = btn.dataset.featGroup;
        document.querySelectorAll("[data-feat-group]").forEach((b) => b.classList.toggle("active", b === btn));
        renderFeatureInputs();
      });
    });

    // JSON Quick Paste
    $("toggleJsonPasteBtn")?.addEventListener("click", () => $("jsonPasteBox")?.classList.toggle("hidden"));
    $("applyJsonPasteBtn")?.addEventListener("click", () => {
      try {
        const parsed = JSON.parse($("jsonPasteInput").value || "{}");
        const src = parsed.features && typeof parsed.features === "object" ? parsed.features : parsed;
        let count = 0;
        for (const name of state.featureNames) {
          if (src[name] !== undefined && Number.isFinite(Number(src[name]))) {
            state.features[name] = Number(src[name]);
            count += 1;
          }
        }
        renderFeatureInputs();
        $("jsonPasteBox")?.classList.add("hidden");
        showToast(`Đã nạp ${count}/30 đặc trưng từ JSON!`);
      } catch (_) {
        showToast("JSON không hợp lệ — hãy kiểm tra lại cú pháp.");
      }
    });

    // Threshold slider
    $("thresholdSlider")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      if ($("thresholdValLabel")) $("thresholdValLabel").textContent = `${v.toFixed(2)} (${Math.round(v * 100)}%)`;
    });

    $("runScreenBtn")?.addEventListener("click", () => runScreening(false));
    $("saveScreenBtn")?.addEventListener("click", () => runScreening(true));
    $("printReportBtn")?.addEventListener("click", () => window.print());

    $("bookFromResultBtn")?.addEventListener("click", () => {
      if (state.lastSavedCaseCode && $("bookCaseCode")) $("bookCaseCode").value = state.lastSavedCaseCode;
      switchTab("consult");
    });

    // Tab 3 sliders & batch
    ["simWorstRadius", "simWorstPerimeter", "simWorstConcavePts", "simMeanConcavity"].forEach((id) => {
      $(id)?.addEventListener("input", () => {
        if ($("simWorstRadiusVal")) $("simWorstRadiusVal").textContent = Number($("simWorstRadius").value).toFixed(1);
        if ($("simWorstPerimeterVal")) $("simWorstPerimeterVal").textContent = Number($("simWorstPerimeter").value).toFixed(1);
        if ($("simWorstConcavePtsVal")) $("simWorstConcavePtsVal").textContent = Number($("simWorstConcavePts").value).toFixed(3);
        if ($("simMeanConcavityVal")) $("simMeanConcavityVal").textContent = Number($("simMeanConcavity").value).toFixed(3);
      });
    });
    $("runSimPredictBtn")?.addEventListener("click", runSensitivityCheck);
    $("runBatchTriageBtn")?.addEventListener("click", runBatchTriage);

    // Tab 4 booking
    $("bookDoctorSelect")?.addEventListener("change", (e) => {
      state.selectedDoctorId = e.target.value;
      renderDoctorsGrid();
    });
    $("bookingForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await apiJson("/api/hospital/appointments", {
          method: "POST",
          body: JSON.stringify({
            doctor_id: $("bookDoctorSelect").value,
            consult_type: $("bookConsultType").value,
            slot_date: $("bookDate").value,
            slot_time: $("bookTime").value,
            case_code: $("bookCaseCode").value.trim(),
            note: $("bookNote").value.trim(),
          }),
        });
        showToast(`Đã đặt lịch thành công! Mã lịch hẹn: ${res.appointment.booking_code}`);
        if ($("bookNote")) $("bookNote").value = "";
        await refreshHospitalData();
      } catch (err) {
        showToast(`Lỗi đặt lịch: ${err.message}`);
      }
    });
    $("reloadApptsBtn")?.addEventListener("click", refreshHospitalData);

    // Tab 5 records filters, modal & CSV
    $("recordSearchInput")?.addEventListener("input", renderRecordsTable);
    $("recordTierFilter")?.addEventListener("change", renderRecordsTable);
    $("exportRecordsCsvBtn")?.addEventListener("click", exportRecordsCsv);
    $("recordModalClose")?.addEventListener("click", closeRecordModal);
    $("recordModalBackdrop")?.addEventListener("click", closeRecordModal);

    // Logout
    $("logoutBtn")?.addEventListener("click", async () => {
      try {
        await apiJson("/api/auth/logout", { method: "POST" });
      } catch (_) {}
      window.location.href = "/login";
    });
  }

  function init() {
    applyTheme(state.theme);
    $("themeToggleBtn")?.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
    if (state.page === "hospital") initHospitalPage();
    else initLoginPage();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
