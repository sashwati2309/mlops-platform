// Applies the saved theme before the first paint, so the page does not flash.
// A separate file because the content security policy does not allow inline scripts.
(function () {
  try {
    var t = localStorage.getItem("driftwise.theme") || "system";
    var dark =
      t === "dark" || (t === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
    var d = localStorage.getItem("driftwise.density");
    if (d) document.documentElement.dataset.density = d;
  } catch (e) {
    /* storage can be blocked: keep the default theme */
  }
})();
