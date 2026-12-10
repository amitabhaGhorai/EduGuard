/* EduGuard interface behaviour. No frameworks, no network calls except the retrain status poll. */
(function () {
  "use strict";
  var root = document.documentElement;
  function store(key, val) {
    try { if (val === undefined) { return localStorage.getItem(key); } localStorage.setItem(key, val); } catch (e) { return null; }
  }
  function $all(sel, ctx) { return Array.prototype.slice.call((ctx || document).querySelectorAll(sel)); }

  /* theme */
  var themeBtn = document.getElementById("theme-btn");
  function paintThemeBtn() {
    if (!themeBtn) { return; }
    var dark = root.getAttribute("data-theme") === "dark";
    themeBtn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    themeBtn.querySelector(".t-moon").style.display = dark ? "none" : "";
    themeBtn.querySelector(".t-sun").style.display = dark ? "" : "none";
  }
  if (themeBtn) {
    paintThemeBtn();
    themeBtn.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      store("eg-theme", next);
      paintThemeBtn();
    });
  }

  /* mobile navigation */
  var menuBtn = document.getElementById("menu-btn"), scrim = document.getElementById("scrim");
  if (menuBtn) { menuBtn.addEventListener("click", function () { document.body.classList.toggle("nav-open"); }); }
  if (scrim) { scrim.addEventListener("click", function () { document.body.classList.remove("nav-open"); }); }
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") { document.body.classList.remove("nav-open"); } });

  /* show or hide a password */
  $all("[data-toggle-password]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var input = btn.parentNode.querySelector("input");
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
    });
  });

  /* password strength */
  $all("input[data-strength]").forEach(function (input) {
    var bar = document.getElementById(input.getAttribute("data-strength"));
    if (!bar) { return; }
    input.addEventListener("input", function () {
      var v = input.value, score = 0;
      if (v.length >= 8) { score++; }
      if (v.length >= 12) { score++; }
      if (/[A-Za-z]/.test(v) && /\d/.test(v)) { score++; }
      if (/[^A-Za-z0-9]/.test(v) || (/[a-z]/.test(v) && /[A-Z]/.test(v))) { score++; }
      var colors = ["var(--bad)", "var(--bad)", "#d99320", "var(--ok)", "var(--ok)"];
      bar.firstElementChild.style.width = (v ? Math.max(score, 1) * 25 : 0) + "%";
      bar.firstElementChild.style.background = colors[score];
    });
  });

  /* fill the predict form from an example profile */
  $all("[data-fill]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var vals = JSON.parse(btn.getAttribute("data-fill"));
      Object.keys(vals).forEach(function (name) {
        var el = document.querySelector('[name="' + name + '"]');
        if (el) { el.value = vals[name]; }
      });
    });
  });

  /* stop double submits */
  $all("form[data-lock]").forEach(function (form) {
    form.addEventListener("submit", function () {
      $all("button[type=submit]", form).forEach(function (b) {
        setTimeout(function () { b.disabled = true; b.textContent = b.getAttribute("data-busy") || "Working…"; }, 0);
      });
    });
  });
  $all("form[data-confirm]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (!window.confirm(form.getAttribute("data-confirm"))) { e.preventDefault(); }
    });
  });

  /* file drop zone */
  $all(".dropzone").forEach(function (zone) {
    var input = zone.querySelector("input[type=file]"), name = zone.querySelector("[data-filename]");
    function show() { if (input.files.length && name) { name.textContent = input.files[0].name; } }
    input.addEventListener("change", show);
    ["dragenter", "dragover"].forEach(function (ev) {
      zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove("over"); });
    });
    zone.addEventListener("drop", function (e) {
      if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; show(); }
    });
  });

  /* print */
  $all("[data-print]").forEach(function (b) { b.addEventListener("click", function () { window.print(); }); });

  /* 14-day roadmap checklist, remembered in this browser only */
  var road = document.getElementById("roadmap");
  if (road) {
    var key = "eg-road-" + road.getAttribute("data-id");
    var boxes = $all("input[type=checkbox]", road), saved = {};
    try { saved = JSON.parse(store(key) || "{}"); } catch (e) { saved = {}; }
    var fill = document.getElementById("road-fill"), label = document.getElementById("road-label");
    var update = function () {
      var done = boxes.filter(function (b) { return b.checked; }).length;
      if (fill) { fill.style.width = (boxes.length ? 100 * done / boxes.length : 0) + "%"; }
      if (label) { label.textContent = done + " of " + boxes.length + " tasks done"; }
      $all(".tl-day", road).forEach(function (d) {
        var inputs = $all("input", d);
        d.classList.toggle("done", inputs.length > 0 && inputs.every(function (i) { return i.checked; }));
      });
    };
    boxes.forEach(function (b) {
      b.checked = !!saved[b.value];
      b.addEventListener("change", function () {
        saved[b.value] = b.checked;
        store(key, JSON.stringify(saved));
        update();
      });
    });
    update();
  }

  /* retraining progress */
  var box = document.getElementById("train-box");
  if (box && box.getAttribute("data-running") === "1") {
    var msg = document.getElementById("train-msg"), logEl = document.getElementById("train-log");
    var poll = function () {
      fetch(box.getAttribute("data-url"), { credentials: "same-origin" })
        .then(function (r) { return r.json(); })
        .then(function (s) {
          if (logEl) { logEl.textContent = s.log || ""; logEl.scrollTop = logEl.scrollHeight; }
          if (!s.running) { window.location.reload(); return; }
          setTimeout(poll, 2500);
        })
        .catch(function () { if (msg) { msg.textContent = "Lost contact with the server. Reload to check."; } });
    };
    setTimeout(poll, 1500);
  }

  /* live summary and consistency checks on the predict form */
  $all("form[data-predict]").forEach(function (form) {
    var val = function (n) { var el = form.elements[n]; return el ? parseFloat(el.value) : NaN; };
    var set = function (id, t) { var e = document.getElementById(id); if (e) { e.textContent = t; } };
    var fmt = function (x) { return isFinite(x) ? x.toLocaleString(undefined, {maximumFractionDigits: 1}) : "-"; };
    var rules = [
      ["assignments_submitted", "assignments_due", "Assignments handed in can't be more than assignments due."],
      ["assignments_late", "assignments_submitted", "Late hand-ins can't be more than assignments handed in."]
    ];
    function update() {
      var due = val("assignments_due"), sub = val("assignments_submitted"), late = val("assignments_late");
      var a = val("avg_assignment_marks"), t = val("avg_test_marks");
      set("s-complete", due > 0 ? sub + " of " + due + " (" + Math.round(100 * sub / due) + "%)" : "none due yet");
      set("s-late", sub > 0 ? late + " of " + sub + " (" + Math.round(100 * late / sub) + "%)" : "-");
      set("s-cpd", isFinite(a + t) ? Math.round((a + t) / 2) + "%" : "-");
      set("s-recent", isFinite(val("study_hours_per_week")) ? fmt(val("study_hours_per_week") / 7) + " h" : "-");
      var problems = [];
      rules.forEach(function (r) {
        var a = form.elements[r[0]], b = form.elements[r[1]], bad = val(r[0]) > val(r[1]);
        if (bad) { problems.push(r[2]); }
        if (a) { a.classList.toggle("invalid", bad); }
      });
      var box = document.getElementById("s-problems");
      if (box) { box.hidden = !problems.length; box.innerHTML = problems.map(function (p) { return "<p></p>"; }).join(""); 
        Array.prototype.forEach.call(box.children, function (el, i) { el.textContent = problems[i]; }); }
      form._hasProblems = problems.length > 0;
    }
    form.addEventListener("input", update);
    form.addEventListener("change", update);
    $all("[data-fill]").forEach(function (b) { b.addEventListener("click", function () { setTimeout(update, 0); }); });
    form.addEventListener("submit", function (e) {
      if (form._hasProblems) { e.preventDefault(); e.stopImmediatePropagation();
        var box = document.getElementById("s-problems"); if (box) { box.scrollIntoView({block: "center"}); } }
    }, true);
    update();
  });
})();
