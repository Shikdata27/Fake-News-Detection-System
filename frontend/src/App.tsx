import { useTranslation } from "react-i18next";
import { NavLink, Route, Routes } from "react-router";
import { HealthBanner } from "@/components/HealthBanner";
import { Button } from "@/components/ui/button";
import { AboutPage } from "@/pages/AboutPage";
import { CheckPage } from "@/pages/CheckPage";
import { LatestPage } from "@/pages/LatestPage";

const LANGS = [["en", "English"], ["hi", "हिन्दी"]] as const;

export function App() {
  const { t, i18n } = useTranslation();
  const link = ({ isActive }: { isActive: boolean }) =>
    isActive ? "font-semibold" : "text-muted-foreground hover:text-foreground";

  return (
    <div className="mx-auto max-w-3xl px-4 py-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <nav className="flex gap-4 text-sm">
          <NavLink to="/" end className={link}>{t("nav.check")}</NavLink>
          <NavLink to="/latest" className={link}>{t("nav.latest")}</NavLink>
          <NavLink to="/about" className={link}>{t("nav.about")}</NavLink>
        </nav>
        <div role="group" aria-label={t("app.language")} className="flex gap-1">
          {LANGS.map(([code, name]) => (
            <Button key={code} size="sm" lang={code} aria-pressed={i18n.language === code}
              variant={i18n.language === code ? "default" : "outline"}
              onClick={() => void i18n.changeLanguage(code)}>
              {name}
            </Button>
          ))}
        </div>
      </header>
      <h1 className="mt-6 text-2xl font-bold">{t("app.title")}</h1>
      <p className="mt-1 text-muted-foreground">{t("app.caption")}</p>
      <HealthBanner />
      <main className="mt-6">
        <Routes>
          <Route path="/" element={<CheckPage />} />
          <Route path="/latest" element={<LatestPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="*" element={<p>{t("notFound")}</p>} />
        </Routes>
      </main>
    </div>
  );
}
