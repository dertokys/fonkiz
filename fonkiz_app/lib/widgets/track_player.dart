import 'dart:async';
import 'dart:io';

import 'package:audioplayers/audioplayers.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

sealed class TrackSource {
  const TrackSource();
  factory TrackSource.url(String url) = UrlTrackSource;
  factory TrackSource.file(String path) = FileTrackSource;
}

class UrlTrackSource extends TrackSource {
  final String url;
  const UrlTrackSource(this.url);
}

class FileTrackSource extends TrackSource {
  final String path;
  const FileTrackSource(this.path);
}

class TrackPlayer extends StatefulWidget {
  final String title;
  final TrackSource? source;

  const TrackPlayer({super.key, required this.title, required this.source});

  @override
  State<TrackPlayer> createState() => _TrackPlayerState();
}

class _TrackPlayerState extends State<TrackPlayer> {
  final AudioPlayer _p = AudioPlayer();

  Duration _dur = Duration.zero;
  Duration _pos = Duration.zero;
  PlayerState _state = PlayerState.stopped;

  StreamSubscription? _subDur;
  StreamSubscription? _subPos;
  StreamSubscription? _subState;

  bool _saving = false;

  @override
  void initState() {
    super.initState();
    _subDur = _p.onDurationChanged.listen((d) => setState(() => _dur = d));
    _subPos = _p.onPositionChanged.listen((p) => setState(() => _pos = p));
    _subState = _p.onPlayerStateChanged.listen((s) => setState(() => _state = s));
  }

  @override
  void dispose() {
    _subDur?.cancel();
    _subPos?.cancel();
    _subState?.cancel();
    _p.dispose();
    super.dispose();
  }

  Duration _clamp(Duration v, Duration max) {
    if (max == Duration.zero) return v;
    if (v < Duration.zero) return Duration.zero;
    if (v > max) return max;
    return v;
  }

  String _fmt(Duration d) {
    final s = d.inSeconds;
    final mm = (s ~/ 60).toString().padLeft(2, '0');
    final ss = (s % 60).toString().padLeft(2, '0');
    return '$mm:$ss';
  }

  Future<void> _play() async {
    final s = widget.source;
    if (s == null) return;

    if (s is UrlTrackSource) {
      await _p.play(UrlSource(s.url));
      return;
    }
    if (s is FileTrackSource) {
      await _p.play(DeviceFileSource(s.path));
      return;
    }
  }

  Future<void> _pause() async => _p.pause();
  Future<void> _stop() async => _p.stop();

  Future<void> _seek(Duration d) async {
    await _p.seek(_clamp(d, _dur));
  }

  String _guessFileName() {
    final s = widget.source;
    if (s is UrlTrackSource) {
      try {
        final u = Uri.parse(s.url);
        final last = u.pathSegments.isNotEmpty ? u.pathSegments.last : '';
        if (last.trim().isNotEmpty) return last;
      } catch (_) {}
      return '${widget.title}.wav';
    }
    if (s is FileTrackSource) {
      final base = File(s.path).uri.pathSegments.isNotEmpty ? File(s.path).uri.pathSegments.last : '';
      if (base.trim().isNotEmpty) return base;
      return '${widget.title}.wav';
    }
    return '${widget.title}.wav';
  }

  void _snack(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
  }

  Future<void> _saveAs() async {
    final s = widget.source;
    if (s == null) return;

    setState(() => _saving = true);
    try {
      final suggested = _guessFileName();

      final savePath = await FilePicker.platform.saveFile(
        dialogTitle: 'Сохранить как…',
        fileName: suggested,
      );

      if (savePath == null || savePath.trim().isEmpty) {
        return;
      }

      final outFile = File(savePath);

      if (s is FileTrackSource) {
        await File(s.path).copy(outFile.path);
        _snack('Сохранено: ${outFile.path}');
        return;
      }

      if (s is UrlTrackSource) {
        final r = await http.get(Uri.parse(s.url)).timeout(const Duration(minutes: 10));
        if (r.statusCode != 200) {
          throw Exception('HTTP ${r.statusCode}');
        }
        await outFile.writeAsBytes(r.bodyBytes, flush: true);
        _snack('Сохранено: ${outFile.path}');
        return;
      }
    } catch (e) {
      _snack('Не удалось сохранить: $e');
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final canSeek = _dur > Duration.zero;
    final disabled = widget.source == null;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(widget.title, style: const TextStyle(fontWeight: FontWeight.w700)),
            const SizedBox(height: 6),
            Row(
              children: [
                Icon(_state == PlayerState.playing ? Icons.play_arrow : Icons.pause),
                const SizedBox(width: 8),
                Expanded(child: Text('${_fmt(_pos)} / ${_fmt(_dur)}')),
              ],
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                ElevatedButton(onPressed: disabled ? null : _play, child: const Text('Играть')),
                OutlinedButton(onPressed: disabled ? null : _pause, child: const Text('Пауза')),
                OutlinedButton(onPressed: disabled ? null : _stop, child: const Text('Стоп')),
                OutlinedButton(
                  onPressed: (disabled || _saving) ? null : _saveAs,
                  child: Text(_saving ? 'Сохранение…' : 'Сохранить как…'),
                ),
              ],
            ),
            const SizedBox(height: 6),
            Slider(
              value: _dur == Duration.zero ? 0.0 : _pos.inMilliseconds.clamp(0, _dur.inMilliseconds).toDouble(),
              max: _dur == Duration.zero ? 1.0 : _dur.inMilliseconds.toDouble(),
              onChanged: (disabled || !canSeek)
                  ? null
                  : (v) async {
                      await _seek(Duration(milliseconds: v.round()));
                    },
            ),
          ],
        ),
      ),
    );
  }
}