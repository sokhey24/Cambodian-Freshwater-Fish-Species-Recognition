(() => {
  "use strict";

  const supportedLanguages = ["en", "km"];
  const dictionaries = {};
  const storageKey = "fishai-language";
  let currentLanguage = "en";

  function getNestedValue(dictionary, key) {
    return key.split(".").reduce((value, part) => {
      return value && Object.prototype.hasOwnProperty.call(value, part)
        ? value[part]
        : undefined;
    }, dictionary);
  }

  function translate(key, values = {}) {
    const text = getNestedValue(dictionaries[currentLanguage], key);
    if (typeof text !== "string") return key;
    return text.replace(/\{(\w+)\}/g, (_, name) => {
      return values[name] === undefined ? `{${name}}` : String(values[name]);
    });
  }

  async function loadDictionary(language) {
    if (dictionaries[language]) return dictionaries[language];
    const response = await fetch(`i18n/${language}.json`, {
      headers: { Accept: "application/json" }
    });
    if (!response.ok) {
      throw new Error(`Could not load the ${language} translation file.`);
    }
    const dictionary = await response.json();
    if (!dictionary || typeof dictionary !== "object" || Array.isArray(dictionary)) {
      throw new Error(`The ${language} translation file is invalid.`);
    }
    dictionaries[language] = dictionary;
    return dictionary;
  }

  function applyTranslations() {
    document.documentElement.lang = currentLanguage;
    document.title = translate("app.documentTitle");
    document.querySelectorAll("[data-i18n]").forEach(element => {
      element.textContent = translate(element.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-content]").forEach(element => {
      element.setAttribute("content", translate(element.dataset.i18nContent));
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach(element => {
      element.setAttribute("placeholder", translate(element.dataset.i18nPlaceholder));
    });
    document.querySelectorAll("[data-i18n-aria-label]").forEach(element => {
      element.setAttribute("aria-label", translate(element.dataset.i18nAriaLabel));
    });
    document.querySelectorAll("[data-i18n-title]").forEach(element => {
      element.setAttribute("title", translate(element.dataset.i18nTitle));
    });
    document.querySelectorAll("[data-i18n-alt]").forEach(element => {
      element.setAttribute("alt", translate(element.dataset.i18nAlt));
    });
    const selector = document.getElementById("languageSelect");
    if (selector) selector.value = currentLanguage;
    document.dispatchEvent(new CustomEvent("fishai:languagechange", {
      detail: { language: currentLanguage }
    }));
  }

  async function setLanguage(language) {
    if (!supportedLanguages.includes(language) || language === currentLanguage) return;
    try {
      await loadDictionary(language);
      currentLanguage = language;
      try {
        localStorage.setItem(storageKey, language);
      } catch (error) {
        console.warn("Language preference could not be saved in this browser.", error);
      }
      applyTranslations();
    } catch (error) {
      console.error("Language change failed.", error);
      const selector = document.getElementById("languageSelect");
      if (selector) selector.value = currentLanguage;
    }
  }

  async function initialize() {
    let savedLanguage = "en";
    try {
      const saved = localStorage.getItem(storageKey);
      if (supportedLanguages.includes(saved)) savedLanguage = saved;
    } catch (error) {
      console.warn("Saved language preference could not be read.", error);
    }

    for (const language of supportedLanguages) {
      try {
        await loadDictionary(language);
      } catch (error) {
        console.error("Translation file could not be loaded.", error);
      }
    }

    currentLanguage = dictionaries[savedLanguage]
      ? savedLanguage
      : dictionaries.en
        ? "en"
        : "km";
    applyTranslations();
    return currentLanguage;
  }

  const ready = initialize().catch(error => {
    console.error("Internationalization could not be initialized.", error);
    applyTranslations();
    return currentLanguage;
  });

  window.FishI18n = Object.freeze({
    ready,
    t: translate,
    setLanguage,
    getLanguage: () => currentLanguage
  });
})();
