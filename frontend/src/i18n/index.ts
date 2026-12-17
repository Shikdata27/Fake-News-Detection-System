import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import en from "./en.json";
import hi from "./hi.json";

const KEY = "fn.lang";

function stored(): string | null {
  try { return localStorage.getItem(KEY); } catch { return null; }
}

i18n.on("languageChanged", (lng) => {
  document.documentElement.lang = lng;
  try { localStorage.setItem(KEY, lng); } catch { /* private mode: not remembered */ }
});

void i18n.use(initReactI18next).init({
  resources: { en: { translation: en }, hi: { translation: hi } },
  lng: stored() ?? (navigator.language?.startsWith("hi") ? "hi" : "en"),
  fallbackLng: "en",
  interpolation: { escapeValue: false }, // React escapes on render
});

export default i18n;
