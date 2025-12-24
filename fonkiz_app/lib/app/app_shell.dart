import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import '../pages/fonk_page.dart';
import '../pages/beat_page.dart';
import '../pages/stems_page.dart';
import '../pages/train_page.dart';
import '../pages/help_page.dart';
import '../pages/fx_page.dart';

class AppShell extends StatefulWidget {
  const AppShell({super.key});

  @override
  State<AppShell> createState() => _AppShellState();
}

class _AppShellState extends State<AppShell> with TickerProviderStateMixin {
  late final TabController _tabs;

  final TextEditingController _baseUrlCtrl = TextEditingController(text: 'http://127.0.0.1:8000');

  bool _healthOk = false;
  String _healthMsg = '...';

  @override
  void initState() {
    super.initState();
    _tabs = TabController(length: 6, vsync: this);
    Future.microtask(_checkHealth);
  }

  @override
  void dispose() {
    _tabs.dispose();
    _baseUrlCtrl.dispose();
    super.dispose();
  }

  String get baseUrl => _baseUrlCtrl.text.trim().replaceAll(RegExp(r'/$'), '');

  Uri u(String path) => Uri.parse('$baseUrl$path');

  Future<bool> _checkHealth() async {
    setState(() {
      _healthOk = false;
      _healthMsg = '...';
    });

    try {
      final r = await http.get(u('/health')).timeout(const Duration(seconds: 6));
      if (r.statusCode == 200) {
        setState(() {
          _healthOk = true;
          _healthMsg = 'ОК';
        });
        return true;
      } else {
        setState(() {
          _healthOk = false;
          _healthMsg = 'HTTP ${r.statusCode}';
        });
        return false;
      }
    } catch (e) {
      setState(() {
        _healthOk = false;
        _healthMsg = '$e';
      });
      return false;
    }
  }

  Future<bool> ensureHealth() async {
    if (_healthOk) return true;
    return _checkHealth();
  }

  void snack(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
  }

  Widget _topBar() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: LayoutBuilder(
          builder: (context, c) {
            final narrow = c.maxWidth < 520;

            final tf = TextField(
              controller: _baseUrlCtrl,
              decoration: const InputDecoration(
                labelText: 'Backend URL',
                border: OutlineInputBorder(),
              ),
              onSubmitted: (_) async {
                await _checkHealth();
              },
            );

            final btn = ElevatedButton(
              onPressed: () async {
                await _checkHealth();
              },
              child: const Text('Проверить'),
            );

            final statusRow = Row(
              children: [
                Icon(_healthOk ? Icons.check_circle : Icons.cancel, color: _healthOk ? Colors.green : Colors.red),
                const SizedBox(width: 8),
                Expanded(child: Text('Health: $_healthMsg')),
              ],
            );

            if (narrow) {
              return Column(
                children: [
                  tf,
                  const SizedBox(height: 10),
                  SizedBox(width: double.infinity, child: btn),
                  const SizedBox(height: 10),
                  statusRow,
                ],
              );
            }

            return Column(
              children: [
                Row(
                  children: [
                    Expanded(child: tf),
                    const SizedBox(width: 12),
                    btn,
                  ],
                ),
                const SizedBox(height: 10),
                statusRow,
              ],
            );
          },
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final deps = PageDeps(
      baseUrl: () => baseUrl,
      u: (p) => u(p),
      ensureHealth: ensureHealth,
      snack: snack,
    );

    return Scaffold(
      appBar: AppBar(
        title: const Text('Fonkiz'),
        bottom: TabBar(
          controller: _tabs,
          tabs: const [
            Tab(text: 'Фонк'),
            Tab(text: 'Перенос бита'),
            Tab(text: 'Стемы'),
            Tab(text: 'Обучение'),
            Tab(text: 'Эффекты'),
            Tab(text: 'Инструкция'),
          ],
        ),
      ),
      body: Column(
        children: [
          Padding(padding: const EdgeInsets.all(12), child: _topBar()),
          Expanded(
            child: TabBarView(
              controller: _tabs,
              children: [
                FonkPage(deps: deps),
                BeatPage(deps: deps),
                StemsPage(deps: deps),
                TrainPage(deps: deps),
                FxPage(deps: deps),
                const HelpPage(),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class PageDeps {
  final String Function() baseUrl;
  final Uri Function(String path) u;
  final Future<bool> Function() ensureHealth;
  final void Function(String msg) snack;

  PageDeps({
    required this.baseUrl,
    required this.u,
    required this.ensureHealth,
    required this.snack,
  });
}