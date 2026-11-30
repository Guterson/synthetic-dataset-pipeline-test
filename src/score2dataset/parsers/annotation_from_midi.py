import csv
import sys
from decimal import Decimal, getcontext
import mido

getcontext().prec = 40


def convert(input_file, output_file):
    midi = mido.MidiFile(input_file)
    ticks_per_beat = Decimal(midi.ticks_per_beat)
    tempo = next(
        (
            msg.tempo
            for msg in mido.merge_tracks(midi.tracks)
            if msg.type == "set_tempo"
        ),
        500_000,
    )

    seconds = Decimal(0)

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_seconds", "midi_pitch"])

        for event in mido.merge_tracks(midi.tracks):
            # event.time is the delta, in ticks, since the previous event.
            seconds += (
                Decimal(event.time)
                * Decimal(tempo)
                / (ticks_per_beat * Decimal(1_000_000))
            )

            if event.type == "set_tempo":
                tempo = event.tempo
            elif event.type == "note_on" and event.velocity > 0:
                writer.writerow([f"{seconds:.15f}", event.note])


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
