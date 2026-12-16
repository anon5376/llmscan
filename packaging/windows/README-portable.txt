llmscan for Windows (portable build, unsigned)

Unzip anywhere you can write to, then:

  llmscan-app.exe    the desktop app (a window; or your web browser when the Microsoft
                     Edge WebView2 Runtime is not installed)
  llmscan.exe        the command line, e.g.  llmscan.exe --help   llmscan.exe app --browser

Everything runs on this computer. The app listens on 127.0.0.1 only, makes no network
requests of its own and does not download models. The window is drawn by the Microsoft Edge
WebView2 Runtime, which contacts Microsoft by itself; llmscan.exe app --browser avoids it. Windows SmartScreen may warn on first start because
the executables are not signed: choose "More info" then "Run anyway".

To remove it, delete this folder. Job records live in %USERPROFILE%\.llmscan and
%LOCALAPPDATA%\llmscan.
