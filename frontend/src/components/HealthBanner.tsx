import { useQuery } from "@tanstack/react-query";
import { TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import { health } from "@/api/client";
import { Alert } from "@/components/ui/alert";

export function HealthBanner() {
  const { t } = useTranslation();
  const { data, isError } = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => health(signal),
    refetchInterval: 60_000,
    retry: 1,
  });
  const problem = isError ? "unreachable" : data && data.status !== "ok" ? data.status : null;
  if (!problem) return null;
  return <Alert role="status" tone="warning" className="mt-4" icon={<TriangleAlert size={18} />}
    title={t(`health.${problem}`)} />;
}
