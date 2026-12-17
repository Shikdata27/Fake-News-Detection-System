import { CircleX } from "lucide-react";
import { useTranslation } from "react-i18next";
import { ApiError } from "@/api/client";
import { Alert } from "@/components/ui/alert";

export function ErrorAlert({ error }: { error: Error }) {
  const { t } = useTranslation();
  const api = error instanceof ApiError ? error : null;
  return (
    <Alert role="alert" tone="danger" icon={<CircleX size={18} />} title={t("error.title")}>
      <p>{t(`error.${api?.code ?? "unexpected"}`, { defaultValue: t("error.unexpected") })}</p>
      {api?.retryAfter && <p>{t("error.retryAfter", { seconds: api.retryAfter })}</p>}
      {api?.requestId && <p className="text-muted-foreground">{t("result.requestId", { id: api.requestId })}</p>}
    </Alert>
  );
}
