"""The one `<script>` a website adds. It puts a button in the corner that opens the chat in an
iframe served by the engine, so the host page's scripts and styles cannot reach into the chat."""

LOADER_JS = """(function () {
  var script = document.currentScript;
  var key = script && script.getAttribute("data-key");
  if (!key || !/^[A-Za-z0-9_-]+$/.test(key)) return;
  var origin = new URL(script.src, location.href).origin;
  var frame = document.createElement("iframe");
  frame.title = "Chat";
  frame.src = origin + "/widget/" + key;
  frame.style.cssText =
    "position:fixed;right:20px;bottom:84px;width:min(380px,calc(100vw - 40px));" +
    "height:min(560px,calc(100vh - 120px));border:0;border-radius:18px;background:#fff;" +
    "box-shadow:0 24px 60px rgba(30,27,46,.32);z-index:2147483000;display:none";
  var button = document.createElement("button");
  button.type = "button";
  button.textContent = "Ask";
  button.setAttribute("aria-label", "Open the chat");
  button.setAttribute("aria-expanded", "false");
  button.style.cssText =
    "position:fixed;right:20px;bottom:20px;height:52px;min-width:52px;padding:0 20px;border:0;" +
    "border-radius:26px;background:#5f50c7;color:#fff;font:600 15px system-ui,sans-serif;" +
    "cursor:pointer;box-shadow:0 10px 24px rgba(95,80,199,.45);z-index:2147483000";
  button.addEventListener("click", function () {
    var open = frame.style.display === "none";
    frame.style.display = open ? "block" : "none";
    button.textContent = open ? "Close" : "Ask";
    button.setAttribute("aria-label", open ? "Close the chat" : "Open the chat");
    button.setAttribute("aria-expanded", String(open));
  });
  function mount() {
    document.body.appendChild(frame);
    document.body.appendChild(button);
  }
  if (document.body) mount();
  else document.addEventListener("DOMContentLoaded", mount);
})();
"""
