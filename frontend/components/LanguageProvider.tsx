"use client";

import { createContext, useContext, useEffect, useSyncExternalStore, type ReactNode } from "react";

import { DEFAULT_LANG, DICTIONARIES, LANGUAGES, type Dictionary, type Lang } from "@/lib/i18n";

const STORAGE_KEY = "plantcare-lang";
const CHANGE_EVENT = "plantcare-lang-change";

function readLang(): Lang {
  const stored = window.localStorage.getItem(STORAGE_KEY);
  return LANGUAGES.includes(stored as Lang) ? (stored as Lang) : DEFAULT_LANG;
}

function subscribe(onChange: () => void) {
  window.addEventListener("storage", onChange);
  window.addEventListener(CHANGE_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(CHANGE_EVENT, onChange);
  };
}

export function setLang(lang: Lang) {
  window.localStorage.setItem(STORAGE_KEY, lang);
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

interface LanguageContextValue {
  lang: Lang;
  t: Dictionary;
}

const LanguageContext = createContext<LanguageContextValue>({ lang: DEFAULT_LANG, t: DICTIONARIES[DEFAULT_LANG] });

export function LanguageProvider({ children }: { children: ReactNode }) {
  const lang = useSyncExternalStore(subscribe, readLang, () => DEFAULT_LANG);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  return <LanguageContext.Provider value={{ lang, t: DICTIONARIES[lang] }}>{children}</LanguageContext.Provider>;
}

export function useLanguage() {
  return useContext(LanguageContext);
}
