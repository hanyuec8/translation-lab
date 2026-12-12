import 'package:flutter/material.dart';

import 'src/rust/frb_generated.dart';
import 'ui/lab_home_screen.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await RustLib.init();
  runApp(const TranslationLabV2App());
}

class TranslationLabV2App extends StatelessWidget {
  const TranslationLabV2App({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Translation Lab v2',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(useMaterial3: true).copyWith(
        scaffoldBackgroundColor: Colors.black,
      ),
      home: const LabHomeScreen(),
    );
  }
}
