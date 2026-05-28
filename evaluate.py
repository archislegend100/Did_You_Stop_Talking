import argparse
from dytc.metrics import compute_metrics

def main():
    ap = argparse.ArgumentParser(description="PS metrics (label pairing; scores only if tIoU>0.5 & WER<0.25)")
    ap.add_argument("-g", "--ground_truth", required=True, help="Path to ground-truth CSV")
    ap.add_argument("-p", "--predicted", required=True, help="Path to predicted CSV")
    ap.add_argument("--tiou_thr", type=float, default=0.5, help="tIoU threshold (default 0.5)")
    ap.add_argument("--wer_thr", type=float, default=0.25, help="WER threshold (default 0.25)")
    ap.add_argument("--w_tos", type=float, default=None, help="Weight for TOS in BMS (default env DYT_W_TOS or 1.0)")
    ap.add_argument("--w_scis", type=float, default=None, help="Weight for SCIS in BMS (default env DYT_W_SCIS or 1.0)")
    ap.add_argument("--w_tas", type=float, default=None, help="Weight for TAS in BMS (default env DYT_W_TAS or 1.0)")
    args = ap.parse_args()

    res = compute_metrics(
        gt_csv=args.ground_truth,
        pred_csv=args.predicted,
        tiou_thr=args.tiou_thr,
        wer_thr=args.wer_thr,
        w_tos=args.w_tos, w_scis=args.w_scis, w_tas=args.w_tas
    )

    # Terminal: ONLY these four
    print(f"TOS: {res.TOS:.6f}")
    print(f"SCIS: {res.SCIS:.6f}")
    print(f"TAS: {res.TAS:.6f}")
    print(f"Final Score: {res.Final:.6f}")


if __name__ == "__main__":
    main()