"""Exporte en lecture seule l'historique H1 Exness disponible dans MT5.

MT5 limite l'historique à ce qui est disponible dans le terminal et à son
réglage « Max bars in chart ». Les heures des rates MT5 sont conservées en UTC.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SYMBOL = "XAUUSDm"
OUTPUT_PATH = ROOT / "data" / "raw" / "XAUUSDm_H1_exness.csv"
HISTORY_START_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
H1_DURATION = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class ExportSummary:
    output_path: Path
    first_time_utc: pd.Timestamp
    last_time_utc: pd.Timestamp
    rows: int


def export_history(
    mt5,
    output_path: Path = OUTPUT_PATH,
    *,
    now_utc: Optional[datetime] = None,
) -> ExportSummary:
    """Exporte les bougies clôturées de la plage H1 maximale exposée par MT5."""
    if now_utc is None:
        now = pd.Timestamp.now(tz="UTC")
    else:
        now = pd.Timestamp(now_utc)
        if now.tzinfo is None:
            raise ValueError("now_utc doit inclure un fuseau horaire")
        now = now.tz_convert("UTC")

    if not mt5.initialize():
        raise RuntimeError(f"Connexion MT5 impossible (code {mt5.last_error()[0]})")

    try:
        account = mt5.account_info()
        if account is None or "exness" not in str(account.server).lower():
            raise RuntimeError("Le terminal MT5 connecté n'est pas un serveur Exness")
        if mt5.symbol_info(SYMBOL) is None:
            raise RuntimeError(f"Symbole MT5 indisponible : {SYMBOL}")

        rates = mt5.copy_rates_range(
            SYMBOL,
            mt5.TIMEFRAME_H1,
            HISTORY_START_UTC,
            now.to_pydatetime(),
        )
        if rates is None:
            raise RuntimeError(f"Lecture de l'historique MT5 impossible (code {mt5.last_error()[0]})")

        bars = pd.DataFrame(rates)
        required = {"time", "open", "high", "low", "close", "tick_volume"}
        missing = required.difference(bars.columns)
        if bars.empty or missing:
            raise RuntimeError(
                "MT5 n'a renvoyé aucune bougie exploitable"
                if bars.empty
                else f"Colonnes manquantes dans les rates MT5 : {sorted(missing)}"
            )

        bars["time"] = pd.to_datetime(bars["time"], unit="s", utc=True)
        bars = bars.loc[bars["time"] + H1_DURATION <= now].copy()
        if bars.empty:
            raise RuntimeError("Aucune bougie H1 clôturée n'est disponible")
        if not bars["time"].is_monotonic_increasing:
            raise RuntimeError("MT5 a renvoyé les bougies dans un ordre non chronologique")
        if bars["time"].duplicated().any():
            raise RuntimeError("MT5 a renvoyé des dates de bougie dupliquées")

        export = bars.loc[:, ["time", "open", "high", "low", "close", "tick_volume"]]
        export = export.rename(columns={"tick_volume": "volume"})
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        export.to_csv(destination, index=False, encoding="utf-8", lineterminator="\n")

        return ExportSummary(
            output_path=destination,
            first_time_utc=export["time"].iloc[0],
            last_time_utc=export["time"].iloc[-1],
            rows=len(export),
        )
    finally:
        mt5.shutdown()


def main() -> None:
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise SystemExit("Le paquet MetaTrader5 n'est pas installé dans .venv") from exc

    summary = export_history(mt5)
    print(f"Fichier : {summary.output_path}")
    print(f"Première date (UTC) : {summary.first_time_utc.isoformat()}")
    print(f"Dernière date (UTC) : {summary.last_time_utc.isoformat()}")
    print(f"Nombre de lignes : {summary.rows}")


if __name__ == "__main__":
    main()
