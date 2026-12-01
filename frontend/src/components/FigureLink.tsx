/** "Open in Figure Studio" for a chart on a result page. */
export function FigureLink({
  analysisId,
  figure,
  onOpen,
}: {
  analysisId: string | null | undefined;
  figure: string;
  onOpen?: (id: string) => void;
}) {
  if (!analysisId || !onOpen) return null;
  return (
    <button
      className="text-button model-chart-edit"
      onClick={() => onOpen(`figure:${analysisId}:${encodeURIComponent(figure)}`)}
    >
      Open in Figure Studio
    </button>
  );
}
