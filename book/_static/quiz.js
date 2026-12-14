/* Quick-check multiple-choice questions.
   Markup (MyST):
   :::::{container} mcq
   Question text, with $math$.
   ::::{container} mcq-option correct
   Option text
   :::{container} mcq-why
   Why this is right (or wrong).
   :::
   ::::
   ...more options...
   :::::
*/
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("div.mcq").forEach(function (quiz, qi) {
    var options = Array.prototype.filter.call(quiz.children, function (el) {
      return el.classList && el.classList.contains("mcq-option");
    });
    if (!options.length) return;
    var label = document.createElement("div");
    label.className = "mcq-label";
    label.textContent = "Quick check";
    quiz.insertBefore(label, quiz.firstChild);
    var hint = document.createElement("div");
    hint.className = "mcq-hint";
    hint.textContent = "Choose an answer.";
    options[0].parentNode.insertBefore(hint, options[0]);
    var letters = "ABCDEFGH";
    options.forEach(function (opt, i) {
      opt.setAttribute("role", "button");
      opt.setAttribute("tabindex", "0");
      var badge = document.createElement("span");
      badge.className = "mcq-letter";
      badge.textContent = letters[i];
      opt.insertBefore(badge, opt.firstChild);
      var choose = function () {
        var right = opt.classList.contains("correct");
        opt.classList.add(right ? "mcq-right" : "mcq-wrong");
        opt.classList.add("mcq-chosen");
        if (right) {
          quiz.classList.add("mcq-done");
          hint.textContent = "Correct.";
        } else {
          hint.textContent = "Not quite. Read why, then try another answer.";
        }
      };
      opt.addEventListener("click", function (e) {
        if (e.target.closest("a")) return;
        choose();
      });
      opt.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(); }
      });
    });
  });
});
