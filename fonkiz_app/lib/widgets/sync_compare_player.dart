import 'package:flutter/material.dart';

import 'track_player.dart';

class SyncComparePlayer extends StatelessWidget {
  final String title;
  final TrackSource? a;
  final TrackSource? b;
  final String aLabel;
  final String bLabel;

  const SyncComparePlayer({
    super.key,
    required this.title,
    required this.a,
    required this.b,
    this.aLabel = 'A',
    this.bLabel = 'B',
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(title, style: const TextStyle(fontWeight: FontWeight.w700)),
          const SizedBox(height: 8),
          TrackPlayer(title: aLabel, source: a),
          TrackPlayer(title: bLabel, source: b),
          const SizedBox(height: 6),
          const Text(
            '',
          ),
        ]),
      ),
    );
  }
}