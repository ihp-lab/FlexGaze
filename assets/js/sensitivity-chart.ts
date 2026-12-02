// Sensitivity chart: crop-sensitivity curves from window.FLEXGAZE_SENSITIVITY
// (assets/data/sensitivity.js). The legend and every panel are drawn here; each panel is drawn at
// its own pixel width, so type and marks keep their size in any layout.
(function () {
  var data = window.FLEXGAZE_SENSITIVITY;
  var chart = document.querySelector(".sensitivity-chart") as HTMLElement;
  var NS = "http://www.w3.org/2000/svg";

  if (!data) {
    var message = document.createElement("p");
    message.className = "sensitivity-message";
    message.textContent = "The chart data could not be loaded.";
    chart.appendChild(message);
    return;
  }

  type Attributes = Record<string, string | number>;
  // Where a text goes and how it looks: its anchor point, its class, and its text-anchor (middle by default).
  interface TextPlace {
    x: number;
    y: number;
    className: string;
    anchor?: string;
  }
  interface Series {
    key: string;
    name: string;
    marker: string;
    legend: { tag: string; attrs: Attributes };
  }

  // In legend order; drawn in reverse, so FlexGaze ends up on top.
  var SERIES: Series[] = [
    {
      key: "flexgaze",
      name: "FlexGaze-B",
      marker: "square",
      legend: { tag: "rect", attrs: { x: 10, y: 2.5, width: 7, height: 7 } },
    },
    {
      key: "unigaze",
      name: "UniGaze-H",
      marker: "diamond",
      legend: { tag: "path", attrs: { d: "M14 1.6 18.4 6 14 10.4 9.6 6Z" } },
    },
    {
      key: "gat",
      name: "GaT + ST-WSGE",
      marker: "circle",
      legend: { tag: "circle", attrs: { cx: 14, cy: 6, r: 3.9 } },
    },
  ];
  var DRAW_ORDER = SERIES.slice().reverse();
  var CROP_TICKS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0];
  var X_TITLE: Record<string, string> = {
    "crop-scale": "Eye distance / crop side",
    "center-shift": "Center shift / eye distance",
  };
  var FAMILY: Record<string, string> = { "crop-scale": "crop scale", "center-shift": "center shift" };
  var METHODS = SERIES.map(function (s) {
    return s.name;
  });
  // Plot area width over height, as in one panel of the paper's figure.
  var ASPECT = 1.7;

  function el(name: string, attrs: Attributes, parent?: Element) {
    var node = document.createElementNS(NS, name);
    for (var key in attrs) node.setAttribute(key, String(attrs[key]));
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent: Element, value: string, place: TextPlace) {
    var node = el(
      "text",
      { x: place.x, y: place.y, class: place.className, "text-anchor": place.anchor || "middle" },
      parent,
    );
    node.textContent = value;
    return node;
  }

  function legend() {
    var list = chart.querySelector(".sensitivity-legend") as HTMLElement;
    list.setAttribute("aria-label", "Methods");
    SERIES.forEach(function (s) {
      var item = document.createElement("li");
      var icon = el("svg", { viewBox: "0 0 28 12", "aria-hidden": "true" }, item);
      el("line", { x1: 1, y1: 6, x2: 27, y2: 6, class: "sensitivity-line series-" + s.key }, icon);
      var attrs: Attributes = { class: "sensitivity-marker series-" + s.key };
      for (var key in s.legend.attrs) attrs[key] = s.legend.attrs[key];
      el(s.legend.tag, attrs, icon);
      item.appendChild(document.createTextNode(s.name));
      list.appendChild(item);
    });
  }

  // The fewest ticks of a 1-2-2.5-5 step that still leave two to three inside the range.
  function niceTicks(low: number, high: number) {
    var steps: number[] = [];
    [1, 2, 2.5, 5].forEach(function (base) {
      for (var power = -2; power <= 3; power++) steps.push(base * Math.pow(10, power));
    });
    steps.sort(function (a, b) {
      return a - b;
    });
    for (var i = 0; i < steps.length; i++) {
      var step = steps[i],
        ticks = [];
      for (var t = Math.ceil(low / step) * step; t <= high + 1e-9; t += step) ticks.push(+t.toFixed(6));
      if (ticks.length <= 3 && ticks.length >= 2) return ticks;
    }
    return [low, high];
  }

  function marker(group: Element, s: Series, point: { x: number; y: number }) {
    var x = point.x,
      y = point.y;
    var cls = "sensitivity-marker series-" + s.key;
    if (s.marker === "square")
      return el("rect", { x: x - 2.7, y: y - 2.7, width: 5.4, height: 5.4, class: cls }, group);
    if (s.marker === "diamond")
      return el(
        "path",
        {
          d:
            "M" +
            x +
            " " +
            (y - 3.6) +
            "L" +
            (x + 3.6) +
            " " +
            y +
            "L" +
            x +
            " " +
            (y + 3.6) +
            "L" +
            (x - 3.6) +
            " " +
            y +
            "Z",
          class: cls,
        },
        group,
      );
    return el("circle", { cx: x, cy: y, r: 3.0, class: cls }, group);
  }

  function draw(holder: HTMLElement, options: { firstInRow: boolean }) {
    var firstInRow = options.firstInRow;
    while (holder.firstChild) holder.removeChild(holder.firstChild);
    var W = holder.clientWidth;
    if (!W) return;
    var M = { left: firstInRow ? 46 : 32, right: 8, top: 22, bottom: 36 };
    var pw = W - M.left - M.right,
      ph = Math.round((W - 40) / ASPECT);
    var H = M.top + ph + M.bottom;
    var family = holder.getAttribute("data-family") as string;
    var panel = (data as SensitivityData)[holder.getAttribute("data-dataset") as string][family];
    var crop = family === "crop-scale";
    var all: [number, number][] = [];
    SERIES.forEach(function (s) {
      all = all.concat(panel[s.key]);
    });
    var xs = all.map(function (p) {
      return crop ? Math.log(p[0]) : p[0];
    });
    var ys = all.map(function (p) {
      return p[1];
    });
    var x0 = Math.min.apply(null, xs),
      x1 = Math.max.apply(null, xs);
    var y0 = Math.min.apply(null, ys),
      y1 = Math.max.apply(null, ys);
    var mx = (x1 - x0) * 0.04,
      my = (y1 - y0) * 0.08;
    x0 -= mx;
    x1 += mx;
    y0 -= my;
    y1 += my;
    function sx(v: number) {
      return M.left + (((crop ? Math.log(v) : v) - x0) / (x1 - x0)) * pw;
    }
    function sy(v: number) {
      return M.top + ((y1 - v) / (y1 - y0)) * ph;
    }

    var label = holder.getAttribute("data-label");
    var svg = el(
      "svg",
      {
        width: W,
        height: H,
        viewBox: "0 0 " + W + " " + H,
        role: "img",
        "aria-label":
          "Panel " +
          label +
          ", " +
          FAMILY[family] +
          ": mean angular error of " +
          METHODS.slice(0, -1).join(", ") +
          " and " +
          METHODS[METHODS.length - 1] +
          ".",
      },
      holder,
    );

    text(svg, label + ", " + FAMILY[family], {
      x: M.left,
      y: 14,
      className: "sensitivity-panel-title",
      anchor: "start",
    });
    niceTicks(y0, y1).forEach(function (t) {
      el("line", { x1: M.left, x2: W - M.right, y1: sy(t), y2: sy(t), class: "sensitivity-gridline" }, svg);
      text(svg, String(t), { x: M.left - 5, y: sy(t) + 4, className: "sensitivity-tick", anchor: "end" });
    });
    var xticks = crop
      ? CROP_TICKS.filter(function (t) {
          var l = Math.log(t);
          return l >= x0 && l <= x1;
        })
      : [0, 0.25, 0.5, 0.75];
    if (crop && pw < 200)
      xticks = xticks.filter(function (t) {
        return [0.15, 0.2, 0.3, 0.4, 0.6].indexOf(t) >= 0;
      });
    xticks.forEach(function (t) {
      var x = sx(t);
      el("line", { x1: x, x2: x, y1: M.top + ph, y2: M.top + ph + 3, class: "sensitivity-axis" }, svg);
      text(svg, crop ? String(t) : t.toFixed(2), { x: x, y: M.top + ph + 15, className: "sensitivity-tick" });
    });
    if (!crop) el("line", { x1: sx(0), x2: sx(0), y1: M.top, y2: M.top + ph, class: "sensitivity-gridline" }, svg);
    el("line", { x1: M.left, x2: M.left, y1: M.top, y2: M.top + ph, class: "sensitivity-axis" }, svg);
    el("line", { x1: M.left, x2: W - M.right, y1: M.top + ph, y2: M.top + ph, class: "sensitivity-axis" }, svg);
    text(svg, X_TITLE[family], { x: M.left + pw / 2, y: H - 4, className: "sensitivity-axis-title" });
    if (firstInRow) {
      var yTitle = text(svg, "Mean angular error (°)", { x: 0, y: 0, className: "sensitivity-axis-title" });
      yTitle.setAttribute("transform", "translate(11 " + (M.top + ph / 2) + ") rotate(-90)");
    }

    DRAW_ORDER.forEach(function (s) {
      var points = panel[s.key];
      var group = el("g", {}, svg);
      el(
        "polyline",
        {
          points: points
            .map(function (p) {
              return sx(p[0]).toFixed(2) + "," + sy(p[1]).toFixed(2);
            })
            .join(" "),
          class: "sensitivity-line series-" + s.key,
        },
        group,
      );
      points.forEach(function (p) {
        var mark = marker(group, s, { x: +sx(p[0]).toFixed(2), y: +sy(p[1]).toFixed(2) });
        var tip = el("title", {}, mark);
        tip.textContent =
          s.name + ": " + X_TITLE[family].toLowerCase() + " " + p[0].toFixed(3) + ", error " + p[1].toFixed(2) + "°";
      });
    });
  }

  legend();
  var grid = chart.querySelector(".sensitivity-grid") as HTMLElement;
  var holders: HTMLElement[] = Array.prototype.slice.call(grid.querySelectorAll(".sensitivity-panel"));
  var lastWidths = "";
  function drawAll() {
    var widths = holders
      .map(function (h) {
        return h.clientWidth + "@" + h.offsetLeft;
      })
      .join(",");
    if (widths === lastWidths) return;
    lastWidths = widths;
    var left = Math.min.apply(
      null,
      holders.map(function (h) {
        return h.offsetLeft;
      }),
    );
    holders.forEach(function (h) {
      draw(h, { firstInRow: Math.abs(h.offsetLeft - left) < 2 });
    });
  }
  drawAll();
  if (window.ResizeObserver) new ResizeObserver(drawAll).observe(grid);
  else window.addEventListener("resize", drawAll);
})();
