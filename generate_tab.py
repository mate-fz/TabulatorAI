import pretty_midi

TUNING = [40, 45, 50, 55, 59, 64]
STRING_NAMES = ['E', 'A', 'D', 'G', "B", 'e']

def get_possible_positions(pitch, max_fret=24):
    valid_positions = []
    for i, string in enumerate(STRING_NAMES):
        fret = pitch - TUNING[i]
        if 0 <= fret <= max_fret:
            valid_positions.append((i, fret))

    return valid_positions

STRING_PENALTIES = [10.0, 6.0, 2.0, 0.0, 0.0, 1.5]

def select_position(candidates, prev_pos=(3, 9)):
    prev_string, prev_fret = prev_pos
    best_candidate = candidates[0]
    min_cost = float('inf')

    # weights of distances
    W_FRET_DIST = 1.8
    W_STRING_DIST = 0.8
    W_STRING_WEIGHT = 1.0

    for string_idx, fret in candidates:
        # distances
        fret_dist = abs(fret - prev_fret)
        string_dist = abs(string_idx - prev_string)

        string_penalty = STRING_PENALTIES[string_idx] * W_STRING_WEIGHT

        fret_box_penalty = 0.0
        if fret < 7:
            fret_box_penalty = (7 - fret) * 1.5
        elif fret > 16:
            fret_box_penalty = (fret - 16) * 1.0

        open_string_penalty = 8.0 if fret == 0 else 0.0

        cost = (
            (fret_dist * W_FRET_DIST) +
            (string_dist * W_STRING_DIST) +
            string_penalty +
            fret_box_penalty +
            open_string_penalty
        )

        if cost < min_cost:
            min_cost = cost
            best_candidate = (string_idx, fret)


    return best_candidate


if __name__ == '__main__':
    notes = [62, 64, 66, 66, 64, 62, 59, 62, 64, 64, 62, 59, 62]
    notes2 = [76, 74, 72, 71, 69, 67, 65, 76, 74]
    current_pos = (3, 9)
    for n in notes2:
        valid_pos = get_possible_positions(n)
        current_pos = select_position(valid_pos, current_pos)
        print(current_pos)

    print(get_possible_positions(76))

# 62 64 66 66 64 62 57 62 64 64 62 57 62