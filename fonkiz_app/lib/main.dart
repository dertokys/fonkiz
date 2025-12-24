import 'package:flutter/material.dart';
import 'app/app_shell.dart';

void main() {
  runApp(const FonkizApp());
}

class FonkizApp extends StatelessWidget {
  const FonkizApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Fonkiz',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
        useMaterial3: true,
      ),
      home: const AppShell(),
    );
  }
}