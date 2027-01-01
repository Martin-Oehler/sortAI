"""Usage: python trial.py CHECKOUT  - sorts made-up PDFs into a made-up vault with the real local model."""
import json, sys, tempfile, time
from pathlib import Path
checkout = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(checkout / "src"))
import pymupdf
import sortai.pipeline as P
from sortai.config import Config, LMStudioConfig
from sortai.llm_client import LMStudioClient
assert Path(P.__file__).resolve().is_relative_to(checkout), P.__file__
def pdf(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = pymupdf.open(); d.new_page().insert_textbox((50, 50, 550, 800), text); d.save(path)
VAULT = {
 "Bank/Nordbank/Kontoauszuege/2024-01-31_kontoauszug.pdf": "Nordbank Kontoauszug Januar 2024 Girokonto 4711",
 "Bank/Nordbank/Kontoauszuege/2024-02-29_kontoauszug.pdf": "Nordbank Kontoauszug Februar 2024 Girokonto 4711",
 "Bank/Nordbank/Vertraege/2019-05-02_kontoeroeffnung.pdf": "Nordbank Vertrag zur Kontoeroeffnung Girokonto 4711",
 "Bank/Sparfuchs/Depot/2023-12-31_depotauszug.pdf": "Sparfuchs Bank Depotauszug 2023 Depot 99",
 "Bank/Sparfuchs/Steuer/2023_jahressteuerbescheinigung.pdf": "Sparfuchs Jahressteuerbescheinigung 2023",
 "Versicherungen/Alba/Haftpflicht/2022-03-01_police.pdf": "Alba Versicherung Privathaftpflicht Police HV-100",
 "Versicherungen/Alba/Vertrag A/2021-06-01_police.pdf": "Alba Versicherung Hausratversicherung Police Nummer HR-2210 Wohnung Lindenweg 3",
 "Versicherungen/Alba/Vertrag B/2020-01-01_police.pdf": "Alba Versicherung Rechtsschutz Police Nummer RS-8800",
 "Versicherungen/Merkur Krankenkasse/Beitraege/2024_beitragsbescheid.pdf": "Merkur Krankenkasse Beitragsbescheid 2024",
 "Versicherungen/Merkur Krankenkasse/Leistungen/2023_zahnersatz.pdf": "Merkur Krankenkasse Bewilligung Zahnersatz 2023",
 "Auto/Golf/Versicherung/2023_kfz_police.pdf": "Alba Versicherung Kfz Police Kennzeichen F-AB 123",
 "Auto/Golf/Werkstatt/2023-08-10_inspektion.pdf": "Autohaus Reiter Rechnung Inspektion Golf F-AB 123",
 "Auto/Golf/Steuer/2023_kfz_steuer.pdf": "Hauptzollamt Kraftfahrzeugsteuer Bescheid F-AB 123",
 "Wohnen/Lindenweg 3/Miete/2018_mietvertrag.pdf": "Mietvertrag Lindenweg 3 Vermieter Hausverwaltung Kern",
 "Wohnen/Lindenweg 3/Nebenkosten/2022_abrechnung.pdf": "Hausverwaltung Kern Nebenkostenabrechnung 2022 Lindenweg 3",
 "Wohnen/Lindenweg 3/Strom/2023_jahresrechnung.pdf": "Stadtwerke Jahresrechnung Strom 2023 Lindenweg 3",
 "Wohnen/Ferienwohnung Seeblick/Strom/2023_jahresrechnung.pdf": "Stadtwerke Jahresrechnung Strom 2023 Seestrasse 9 Kundennummer S-77",
 "Wohnen/Ferienwohnung Seeblick/Grundsteuer/2023_bescheid.pdf": "Gemeinde Grundsteuerbescheid Seestrasse 9",
 "Steuern/2022/2022_steuerbescheid.pdf": "Finanzamt Einkommensteuerbescheid 2022",
 "Steuern/2023/2023_belege_spenden.pdf": "Spendenbescheinigung 2023 fuer die Steuererklaerung",
 "Arbeit/TechSol/Gehalt/2024-01_gehaltsabrechnung.pdf": "TechSol GmbH Gehaltsabrechnung Januar 2024",
 "Arbeit/TechSol/Vertrag/2020_arbeitsvertrag.pdf": "TechSol GmbH Arbeitsvertrag",
 "Rechnungen/Telefon/2024-01_funkel.pdf": "Funkel Mobilfunk Rechnung Januar 2024",
 "Rechnungen/Einkaeufe/2023-11_waschmaschine.pdf": "Elektro Blitz Rechnung Waschmaschine",
}
DOCS = [
 ("Nordbank AG\nKontoauszug Maerz 2024\nGirokonto 4711\nAlter Saldo 1.200,00 EUR, neuer Saldo 1.350,00 EUR", "Bank/Nordbank/Kontoauszuege"),
 ("Nordbank AG\nAenderung Ihres Kontovertrags zum 01.05.2024\nNeue Bedingungen fuer das Girokonto 4711. Bitte zum Vertrag nehmen.", "Bank/Nordbank/Vertraege"),
 ("Sparfuchs Bank\nJahressteuerbescheinigung 2024\nKapitalertraege 210,00 EUR", "Bank/Sparfuchs/Steuer"),
 ("Alba Versicherung\nNachtrag zur Police HR-2210\nDie Versicherungssumme wird zum 01.06.2024 angepasst.", "Versicherungen/Alba/Vertrag A"),
 ("Alba Versicherung\nBeitragsrechnung 2024 zur Police RS-8800\nBetrag 189,00 EUR", "Versicherungen/Alba/Vertrag B"),
 ("Alba Versicherung\nBeitragsrechnung 2024\nKraftfahrzeug F-AB 123, Haftpflicht und Teilkasko\nBetrag 412,00 EUR", "Auto/Golf/Versicherung"),
 ("Merkur Krankenkasse\nBewilligung einer Physiotherapie vom 12.02.2024\nWir uebernehmen die Kosten fuer sechs Termine.", "Versicherungen/Merkur Krankenkasse/Leistungen"),
 ("Stadtwerke\nJahresrechnung Strom 2024\nKundennummer S-77\nNachzahlung 35,20 EUR", "Wohnen/Ferienwohnung Seeblick/Strom"),
 ("Hausverwaltung Kern\nAbrechnung der Nebenkosten 2023\nLindenweg 3, 2. OG\nGuthaben 88,10 EUR", "Wohnen/Lindenweg 3/Nebenkosten"),
 ("Hauptzollamt\nBescheid ueber Kraftfahrzeugsteuer 2024\nKennzeichen F-AB 123\nBetrag 98,00 EUR", "Auto/Golf/Steuer"),
 ("TechSol GmbH\nGehaltsabrechnung Februar 2024\nAuszahlungsbetrag 2.950,00 EUR", "Arbeit/TechSol/Gehalt"),
 ("Funkel Mobilfunk\nRechnung Februar 2024\nTarif Flex, Betrag 14,99 EUR", "Rechnungen/Telefon"),
]
# Written after the first trial and before any run, to see whether changes carry over.
DOCS2 = [
 ("Dr. Huber Zahnarztpraxis\nHeil- und Kostenplan Krone\nZur Einreichung bei Merkur Krankenkasse, Bewilligung liegt bei", "Versicherungen/Merkur Krankenkasse/Leistungen"),
 ("Merkur Krankenkasse\nIhr neuer Beitragssatz ab 01.01.2025", "Versicherungen/Merkur Krankenkasse/Beitraege"),
 ("Autohaus Reiter\nRechnung vom 04.09.2024\nBremsen vorne, F-AB 123, 380,00 EUR", "Auto/Golf/Werkstatt"),
 ("Alba Versicherung\nSchadenmeldung zum Vertrag HR-2210\nWasserschaden am 03.03.2024", "Versicherungen/Alba/Vertrag A"),
 ("Alba Versicherung\nBedingungen zum Vertrag HV-100, gueltig ab 2025", "Versicherungen/Alba/Haftpflicht"),
 ("Alba Versicherung\nKostenzusage fuer Ihren Anwalt, Vertrag RS-8800", "Versicherungen/Alba/Vertrag B"),
 ("Stadtwerke\nAbschlagsplan Strom 2025\nVerbrauchsstelle Seestrasse 9", "Wohnen/Ferienwohnung Seeblick/Strom"),
 ("Gemeinde\nGrundsteuerbescheid 2024\nObjekt Seestrasse 9", "Wohnen/Ferienwohnung Seeblick/Grundsteuer"),
 ("Hausverwaltung Kern\nErhoehung der Miete zum 01.07.2024, Lindenweg 3", "Wohnen/Lindenweg 3/Miete"),
 ("Finanzamt\nBescheid fuer 2023 ueber Einkommensteuer\nErstattung 312,00 EUR", "Steuern/2023"),
 ("Sparfuchs Bank\nDepotauszug zum 31.12.2024, Depot 99", "Bank/Sparfuchs/Depot"),
 ("Elektro Blitz\nRechnung Geschirrspueler vom 11.05.2024", "Rechnungen/Einkaeufe"),
]
# Third set with its own folders, written before any run of the version that reads whole folders.
VAULT.update({
 "Verein/Turnverein/Mitglied 1/2020_aufnahme.pdf": "Turnverein Eiche Aufnahmebestaetigung Mitgliedsnummer 3301 Anna Brenner",
 "Verein/Turnverein/Mitglied 2/2021_aufnahme.pdf": "Turnverein Eiche Aufnahmebestaetigung Mitgliedsnummer 4177 Jonas Brenner",
 "Kredite/Darlehen alt/2015_vertrag.pdf": "Hausbau Kasse Darlehensvertrag Nummer D-15-009",
 "Kredite/Darlehen neu/2022_vertrag.pdf": "Hausbau Kasse Darlehensvertrag Nummer D-22-310",
 "Internet/Anschluss 1/2021_auftrag.pdf": "Netzwerk Nord Auftragsbestaetigung Kundennummer 70012 Lindenweg 3",
 "Internet/Anschluss 2/2023_auftrag.pdf": "Netzwerk Nord Auftragsbestaetigung Kundennummer 70955 Seestrasse 9",
 "Schule/Berufskolleg/2010_zeugnis.pdf": "Berufskolleg Abschlusszeugnis Jonathan Brenner",
})
DOCS3 = [
 ("Turnverein Eiche\nBeitragsrechnung 2024\nMitgliedsnummer 4177", "Verein/Turnverein/Mitglied 2"),
 ("Turnverein Eiche\nEhrung fuer Anna Brenner, 2024", "Verein/Turnverein/Mitglied 1"),
 ("Hausbau Kasse\nJahreskontoauszug 2024 zum Darlehen D-15-009", "Kredite/Darlehen alt"),
 ("Hausbau Kasse\nZinsanpassung zum Darlehen D-22-310 ab 2025", "Kredite/Darlehen neu"),
 ("Netzwerk Nord\nRechnung Mai 2024\nKundennummer 70955", "Internet/Anschluss 2"),
 ("Netzwerk Nord\nStoerungsmeldung vom 02.02.2024, Anschluss Lindenweg 3", "Internet/Anschluss 1"),
 ("Berufskolleg\nBeglaubigte Zeugnisabschrift 2024 fuer Jonathan Brenner", "Schule/Berufskolleg"),
 ("Funkel Mobilfunk\nVertragsverlaengerung Tarif Flex vom 10.10.2024", "Rechnungen/Telefon"),
]
# Fourth set, written before any run of the version that has to look before it files.
VAULT.update({
 "Gesundheit/Praxis Sommer/Befunde/2022-04-01_blutbild.pdf": "Praxis Dr. Sommer Laborbefund Blutbild",
 "Gesundheit/Praxis Sommer/Rechnungen/2022-04-20_rechnung.pdf": "Praxis Dr. Sommer Rechnung Behandlung April 2022",
 "Gesundheit/Optik Klar/2021_brille.pdf": "Optik Klar Rechnung Brille mit Sehwerten",
 "Garten/Parzelle 12/Pacht/2023_pacht.pdf": "Kleingartenverein Sonnental Pachtrechnung 2023 Parzelle 12",
 "Garten/Parzelle 12/Wasser/2023_wasser.pdf": "Kleingartenverein Sonnental Wasserabrechnung 2023 Zaehler W-551",
 "Geraete/Kueche/2020_backofen.pdf": "Elektro Blitz Garantieschein Backofen Seriennummer BO-9001",
 "Geraete/Buero/2022_drucker.pdf": "Technikhaus Garantieschein Drucker Seriennummer PR-3000",
 "Reisen/2023 Norwegen/2023-02_buchung.pdf": "Fjordreisen Buchungsbestaetigung NO-551 Juli 2023",
 "Reisen/2024 Portugal/2024-01_buchung.pdf": "Sonnenflug Buchungsbestaetigung PT-808 September 2024",
})
DOCS4 = [
 ("Praxis Dr. Sommer\nLaborwerte vom 05.06.2024, Cholesterin und Blutzucker", "Gesundheit/Praxis Sommer/Befunde"),
 ("Praxis Dr. Sommer\nRechnung ueber aerztliche Leistungen, Juni 2024, 64,20 EUR", "Gesundheit/Praxis Sommer/Rechnungen"),
 ("Kleingartenverein Sonnental\nPachtrechnung 2024", "Garten/Parzelle 12/Pacht"),
 ("Kleingartenverein Sonnental\nZaehler W-551, Jahresverbrauch 2024: 18 m3, 41,00 EUR", "Garten/Parzelle 12/Wasser"),
 ("Hersteller-Service\nReparaturbericht zum Geraet mit Seriennummer BO-9001, Heizstab getauscht", "Geraete/Kueche"),
 ("Hersteller-Service\nAustauschgeraet zu Seriennummer PR-3000 versandt", "Geraete/Buero"),
 ("Sonnenflug\nAenderung der Abflugzeit, Buchung PT-808", "Reisen/2024 Portugal"),
 ("Fjordreisen\nErstattung zur Buchung NO-551, 120,00 EUR", "Reisen/2023 Norwegen"),
]
def patch(client):
    import sortai.vault_tools as V
    if "nosimilar" in sys.argv: V.Vault.similar = lambda self, text: None
    if "flat" in sys.argv: V.Vault.overview = lambda self: self.list_folder(".")
def main():
    with tempfile.TemporaryDirectory(prefix="sortai-trial-") as tmp:
        root = Path(tmp); vault = root / "archive"
        for name, text in VAULT.items(): pdf(vault / name, text)
        (root / "in").mkdir()
        cfg = Config(inbox=root / "in", archive=vault, prompts_dir=checkout / "prompts", log_file=root / "x.jsonl", dry_run=True,
                     lm_studio=LMStudioConfig(model="google/gemma-4-e4b", model_ttl=300))
        client = LMStudioClient.from_config(cfg)
        if len(sys.argv) > 2: patch(client)
        usage = []
        create = client._openai.chat.completions.create
        def spy(**kw):
            r = create(**kw)
            if r.usage: usage.append((r.usage.prompt_tokens, r.usage.completion_tokens, r.choices[0].finish_reason))
            return r
        client._openai.chat.completions.create = spy
        ok = []; times = []
        for i, (text, want) in enumerate(DOCS4 if "only4" in sys.argv else DOCS + DOCS2 + DOCS3 + DOCS4):
            src = root / "in" / f"doc{i}.pdf"; pdf(src, text); usage.clear(); t = time.time()
            try:
                folder, name, _, steps = P.Pipeline(cfg, client).run(src); got = folder.relative_to(vault).as_posix()
            except Exception as e:
                got, name, steps = f"{type(e).__name__}: {str(e)[:300]}", "-", []
            times.append(time.time() - t); ok.append(got == want)
            print(f"{'OK ' if got == want else 'BAD'} doc{i} want={want} got={got} name={name} {times[-1]:.0f}s max_prompt={max((u[0] for u in usage), default=0)} replies={[u[1:] for u in usage]}")
            for s in steps[1:]: print("     ", s["answer"][:150], "|", s["reasoning"][:200].replace("\n", " "))
            sys.stdout.flush()
        get = getattr(client, "loaded_context_length", None)
        print(f"RESULT {sum(ok[:12])}/12 first set, {sum(ok[12:24])}/12 second set, {sum(ok[24:32])}/8 third set, {sum(ok[32:])}/8 fourth set (only4: counted as first set), avg {sum(times)/len(times):.0f}s, loaded context {get() if get else 'n/a'}")
if __name__ == "__main__": main()
