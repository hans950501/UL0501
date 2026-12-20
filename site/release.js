// 從 GitHub 公開 API 讀最新 Release，更新頁面上的版本、日期、大小、下載連結與 SHA256。
// 失敗時（離線、API 限流）保留 HTML 裡寫好的預設值，不影響下載。
(function () {
  "use strict";
  var API = "https://api.github.com/repos/hans950501/UL0501/releases/latest";

  function setAll(key, fn) {
    var nodes = document.querySelectorAll('[data-rel="' + key + '"]');
    for (var i = 0; i < nodes.length; i++) fn(nodes[i]);
  }

  function taipeiDate(iso) {
    // 發布時間換算成台灣時間（GMT+8）的日期
    var d = new Date(new Date(iso).getTime() + 8 * 3600 * 1000);
    return d.toISOString().slice(0, 10);
  }

  if (!window.fetch) return;
  fetch(API, { headers: { Accept: "application/vnd.github+json" } })
    .then(function (r) { return r.ok ? r.json() : Promise.reject(r.status); })
    .then(function (rel) {
      var zip = null;
      (rel.assets || []).forEach(function (a) {
        if (/-win64\.zip$/.test(a.name)) zip = a;
      });
      if (!rel.tag_name || !zip) return;

      setAll("tag", function (n) { n.textContent = rel.tag_name; });
      if (rel.published_at) {
        setAll("date", function (n) { n.textContent = taipeiDate(rel.published_at) + " 發布"; });
      }
      setAll("size", function (n) { n.textContent = "約 " + Math.round(zip.size / 1048576) + " MB"; });
      setAll("zip-name", function (n) { n.textContent = zip.name; });
      setAll("zip-link", function (n) { n.href = zip.browser_download_url; });
      var btn = document.getElementById("dl-btn");
      if (btn) btn.href = zip.browser_download_url;

      if (zip.digest && zip.digest.indexOf("sha256:") === 0) {
        var hash = zip.digest.slice(7);
        setAll("sha256", function (n) { n.textContent = hash; });
      }
    })
    .catch(function () { /* 保留預設值 */ });
})();
